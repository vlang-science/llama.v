module engine

import math
import vsl.float.float32

const prefill_batch_tile = 64

struct BatchStepEntry {
	token_id    int
	position    int
	logical_pos int
	context_cap int
	need_logits bool
	remember    bool
	cache       &KvCache = unsafe { nil }
}

fn (m &Model) supports_batched_prefill(backend &ProjectorHandle) bool {
	c := m.config
	if backend.plan != none || backend.loras.len > 0 || !(backend.projector is CpuProjector) {
		return false
	}
	if c.bidirectional || c.gemma4.layers.len > 0 || c.delta.interval > 0
		|| c.short_conv.count > 0 || c.qwen3vl.rope_axes.len > 0 {
		return false
	}
	return true
}

fn (m &Model) forward_batch_tile(entries []BatchStepEntry, mut backend ProjectorHandle) ![][]f32 {
	batch := entries.len
	c := m.config
	norm_options := RmsNormOptions{
		round_variance: c.gemma.embedding_scale > 0 || c.qwen3vl.rope_axes.len > 0 || c.phi3
			|| c.bitnet
	}
	ensure_f32_buf(mut backend.scratch.batch_x, batch * c.dim)
	ensure_f32_buf(mut backend.scratch.batch_normed, batch * c.dim)
	ensure_f32_buf(mut backend.scratch.batch_q, batch * c.q_size)
	ensure_f32_buf(mut backend.scratch.batch_k, batch * c.kv_size)
	ensure_f32_buf(mut backend.scratch.batch_v, batch * c.kv_size)
	ensure_f32_buf(mut backend.scratch.batch_attended, batch * c.q_size)
	ensure_f32_buf(mut backend.scratch.batch_attn_out, batch * c.dim)
	ensure_f32_buf(mut backend.scratch.batch_ffn_out, batch * c.dim)
	ensure_f32_buf(mut backend.scratch.normed, c.dim)

	mut bx := unsafe { backend.scratch.batch_x }
	mut bnormed := unsafe { backend.scratch.batch_normed }
	mut bq := unsafe { backend.scratch.batch_q }
	mut bk := unsafe { backend.scratch.batch_k }
	mut bv := unsafe { backend.scratch.batch_v }
	mut battended := unsafe { backend.scratch.batch_attended }
	mut battn_out := unsafe { backend.scratch.batch_attn_out }
	mut bffn_out := unsafe { backend.scratch.batch_ffn_out }
	mut tmp_dim := unsafe { backend.scratch.normed }

	// 1. Embeddings for all B tokens in the tile.
	for t in 0 .. batch {
		entry := entries[t]
		mut xt := unsafe { bx[t * c.dim..(t + 1) * c.dim] }
		backend.embedding_into(m.embedding, entry.token_id, mut xt)!
		if m.embedding_norm.len > 0 {
			normalize_into(xt, m.embedding_norm, m.embedding_norm_bias, c.epsilon,
				RmsNormOptions{}, mut tmp_dim)
			unsafe {
				C.memcpy(xt.data, tmp_dim.data, uint(c.dim) * sizeof(f32))
			}
		}
		if c.gemma.embedding_scale > 0 {
			float32.scal_unitary(c.gemma.embedding_scale, mut xt)
		}
		if !isnil(m.position_embedding) {
			m.position_embedding.row_into(entry.logical_pos, mut tmp_dim)
			simd_add_in_place(mut xt, tmp_dim)
		}
	}

	// 2. Precompute RoPE cosine/sine tables for all B tokens.
	rope_half := m.rope_freq.len
	use_fast_rope := !c.phi3 && c.gemma.embedding_scale == 0 && !c.bitnet
		&& c.qwen3vl.rope_axes.len == 0
	ensure_f32_buf(mut backend.scratch.batch_cos, batch * rope_half)
	ensure_f32_buf(mut backend.scratch.batch_sin, batch * rope_half)
	mut bcos := unsafe { backend.scratch.batch_cos }
	mut bsin := unsafe { backend.scratch.batch_sin }
	mut local_cos := []f32{}
	mut local_sin := []f32{}
	if c.gemma.sliding_window > 0 {
		local_cos = []f32{len: batch * (c.rope_width / 2)}
		local_sin = []f32{len: batch * (c.rope_width / 2)}
	}
	for t in 0 .. batch {
		entry := entries[t]
		if rope_half > 0 {
			mut ct := unsafe { bcos[t * rope_half..(t + 1) * rope_half] }
			mut st := unsafe { bsin[t * rope_half..(t + 1) * rope_half] }
			if use_fast_rope {
				rope_angles_into(m.rope_freq, entry.logical_pos, mut ct, mut st)
			} else {
				rc, rs := m.decoder_angles(entry.logical_pos, entry.context_cap, none)
				unsafe {
					C.memcpy(ct.data, rc.data, uint(rope_half) * sizeof(f32))
					C.memcpy(st.data, rs.data, uint(rope_half) * sizeof(f32))
				}
			}
		}
		if c.gemma.sliding_window > 0 {
			lw := c.rope_width / 2
			lc, ls := ggml_rope_angles(c.rope_width, c.gemma.local_rope_base,
				c.gemma.local_rope_factor, entry.logical_pos)
			unsafe {
				C.memcpy(&f32(local_cos.data) + t * lw, lc.data, uint(lw) * sizeof(f32))
				C.memcpy(&f32(local_sin.data) + t * lw, ls.data, uint(lw) * sizeof(f32))
			}
		}
	}

	// 3. Transformer blocks with batched QKV, O, and FFN GEMM.
	mut cache_offset := 0
	empty_f32 := []f32{}
	for layer_idx, layer in m.layers {
		// Pre-attention normalization for all B tokens.
		for t in 0 .. batch {
			xt := unsafe { bx[t * c.dim..(t + 1) * c.dim] }
			mut nt := unsafe { bnormed[t * c.dim..(t + 1) * c.dim] }
			normalize_into(xt, layer.attn_norm, layer.attn_norm_bias, c.epsilon, norm_options,
				mut nt)
		}

		// Batched QKV projections.
		attn := &layer.attention
		if !isnil(attn.wqkv) {
			total := c.q_size + 2 * c.kv_size
			ensure_f32_buf(mut backend.scratch.batch_qkv, batch * total)
			mut bqkv := unsafe { backend.scratch.batch_qkv }
			backend.project_batch_into(attn.wqkv, bnormed, batch, mut bqkv)!
			end_key := c.q_size + c.kv_size
			for t in 0 .. batch {
				mut qkv_t := unsafe { bqkv[t * total..(t + 1) * total] }
				add_bias(mut qkv_t, attn.qkv_bias)
				mut qt := unsafe { bq[t * c.q_size..(t + 1) * c.q_size] }
				mut kt := unsafe { bk[t * c.kv_size..(t + 1) * c.kv_size] }
				mut vt := unsafe { bv[t * c.kv_size..(t + 1) * c.kv_size] }
				unsafe {
					C.memcpy(qt.data, qkv_t.data, uint(c.q_size) * sizeof(f32))
					C.memcpy(kt.data, &f32(qkv_t.data) + c.q_size, uint(c.kv_size) * sizeof(f32))
					C.memcpy(vt.data, &f32(qkv_t.data) + end_key, uint(c.kv_size) * sizeof(f32))
				}
				add_bias(mut qt, attn.q_bias)
				add_bias(mut kt, attn.k_bias)
				add_bias(mut vt, attn.v_bias)
			}
		} else {
			backend.project_batch_into(attn.wq, bnormed, batch, mut bq)!
			backend.project_batch_into(attn.wk, bnormed, batch, mut bk)!
			if isnil(attn.wv) {
				unsafe {
					C.memcpy(bv.data, bk.data, uint(batch * c.kv_size) * sizeof(f32))
				}
			} else {
				backend.project_batch_into(attn.wv, bnormed, batch, mut bv)!
			}
			if attn.q_bias.len > 0 || attn.k_bias.len > 0 || attn.v_bias.len > 0 {
				for t in 0 .. batch {
					mut qt := unsafe { bq[t * c.q_size..(t + 1) * c.q_size] }
					mut kt := unsafe { bk[t * c.kv_size..(t + 1) * c.kv_size] }
					mut vt := unsafe { bv[t * c.kv_size..(t + 1) * c.kv_size] }
					add_bias(mut qt, attn.q_bias)
					add_bias(mut kt, attn.k_bias)
					add_bias(mut vt, attn.v_bias)
				}
			}
		}

		// Per-token QKV post-ops (clamp, QK-norm, RoPE, query prescale) and KV cache write.
		uses_rope := c.layer_uses_rope(layer_idx)
		lw := c.rope_width / 2
		for t in 0 .. batch {
			entry := entries[t]
			mut qt := unsafe { bq[t * c.q_size..(t + 1) * c.q_size] }
			mut kt := unsafe { bk[t * c.kv_size..(t + 1) * c.kv_size] }
			mut vt := unsafe { bv[t * c.kv_size..(t + 1) * c.kv_size] }
			if c.qkv_clamp > 0 {
				clamp_projection(mut qt, c.qkv_clamp)
				clamp_projection(mut kt, c.qkv_clamp)
				clamp_projection(mut vt, c.qkv_clamp)
			}
			if attn.q_norm.len > 0 && !c.qk_norm_after_rope {
				round_variance := c.gemma.query_scale > 0 || c.qwen3vl.rope_axes.len > 0
				rms_norm_heads(mut qt, attn.q_norm, c.epsilon, round_variance: round_variance)
				rms_norm_heads(mut kt, attn.k_norm, c.epsilon, round_variance: round_variance)
			}
			if uses_rope {
				ct := if layer.window > 0 {
					unsafe { local_cos[t * lw..(t + 1) * lw] }
				} else if rope_half > 0 {
					unsafe { bcos[t * rope_half..(t + 1) * rope_half] }
				} else {
					empty_f32
				}
				st := if layer.window > 0 {
					unsafe { local_sin[t * lw..(t + 1) * lw] }
				} else if rope_half > 0 {
					unsafe { bsin[t * rope_half..(t + 1) * rope_half] }
				} else {
					empty_f32
				}
				rotate(mut qt, c.head_size, c.rope_layout, ct, st)
				rotate(mut kt, c.head_size, c.rope_layout, ct, st)
			}
			if c.qk_norm_after_rope {
				rms_norm_heads(mut qt, attn.q_norm, c.epsilon, round_variance: true)
				rms_norm_heads(mut kt, attn.k_norm, c.epsilon, round_variance: true)
			}
			if c.gemma.query_scale > 0 {
				float32.scal_unitary(c.gemma.query_scale, mut qt)
			} else if c.phi3 || c.prescale_query {
				float32.scal_unitary(f32(1) / math.sqrtf(f32(c.head_size)), mut qt)
			}
			mut cache := unsafe { entry.cache }
			layer_start := cache_offset * entry.context_cap
			cache.write_kv(layer_start, entry.position, c, kt, vt)!
		}

		// Batched causal FlashAttention across all B query tokens.
		mut max_pos := 0
		mut total_pos := i64(0)
		for t in 0 .. batch {
			p := entries[t].position + 1
			if p > max_pos {
				max_pos = p
			}
			total_pos += i64(p)
		}
		attn_work := total_pos * i64(c.heads) * i64(c.head_size)
		// The parallel FlashAttention kernel reads raw F32 key and value pointers.
		// Compact rows keep the batched projections and use the row reader below.
		if m.options.host_kv_type == .fp32 && !isnil(backend.pool) && c.gemma.attention_cap == 0 && c.alibi_slopes.len == 0
			&& c.head_size >= 32 && attn_work >= attention_parallel_work_threshold * 4 {
			limit := effective_thread_limit(backend.threads)
			workers := math.min(limit, batch)
			if workers > 1 {
				qp_all := unsafe { &f32(bq.data) }
				rp_all := unsafe { &f32(battended.data) }
				scale := causal_attention_scale(c)
				group_size := c.heads / c.kv_heads
				head_size := c.head_size
				kv_size := c.kv_size
				q_size := c.q_size
				kv_heads := c.kv_heads
				window := layer.window
				mut p := unsafe { backend.pool }
				p.execute_chunks(batch, workers, 1, fn [entries, qp_all, rp_all, cache_offset, scale, group_size, head_size, kv_size, q_size, kv_heads, window] (t_start int, t_end int) {
					for t in t_start .. t_end {
						entry := entries[t]
						first := if window > 0 {
							math.max(0, entry.position + 1 - window)
						} else {
							0
						}
						n_pos := entry.position + 1 - first
						start := cache_offset * entry.context_cap + first * kv_size
						kp := unsafe { &f32(entry.cache.keys.data) + start }
						vp := unsafe { &f32(entry.cache.values.data) + start }
						qp := unsafe { qp_all + t * q_size }
						rp := unsafe { rp_all + t * q_size }
						flash_attention_range(qp, kp, vp, rp, 0, kv_heads, group_size, head_size,
							kv_size, n_pos, scale)
					}
				})
			} else {
				ensure_f32_cap(mut backend.scratch.scores, max_pos)
				mut scores := unsafe { backend.scratch.scores }
				for t in 0 .. batch {
					entry := entries[t]
					qt := unsafe { bq[t * c.q_size..(t + 1) * c.q_size] }
					mut at := unsafe { battended[t * c.q_size..(t + 1) * c.q_size] }
					layer_start := cache_offset * entry.context_cap
					attend_dense_cache_into_pool(qt, c, entry.position, entry.position + 1,
						layer_start, layer.window, entry.cache, mut at, mut scores, backend.pool,
						backend.threads)
				}
			}
		} else {
			ensure_f32_cap(mut backend.scratch.scores, m.options.host_kv_type.score_buffer_len(max_pos, c.head_size))
			mut scores := unsafe { backend.scratch.scores }
			for t in 0 .. batch {
				entry := entries[t]
				qt := unsafe { bq[t * c.q_size..(t + 1) * c.q_size] }
				mut at := unsafe { battended[t * c.q_size..(t + 1) * c.q_size] }
				layer_start := cache_offset * entry.context_cap
				attend_dense_cache_into_pool(qt, c, entry.position, entry.position + 1,
					layer_start, layer.window, entry.cache, mut at, mut scores, backend.pool,
					backend.threads)
			}
		}
		cache_offset += c.kv_size

		// Optional attention sub_norm (BitNet) in place.
		if attn.sub_norm.len > 0 {
			for t in 0 .. batch {
				mut at := unsafe { battended[t * c.q_size..(t + 1) * c.q_size] }
				rms_norm_into(at, attn.sub_norm, c.epsilon, RmsNormOptions{
					round_variance: true
				}, mut at)
			}
		}

		// Batched output projection WO @ battended -> battn_out.
		backend.project_batch_into(attn.wo, battended, batch, mut battn_out)!
		for t in 0 .. batch {
			mut ot := unsafe { battn_out[t * c.dim..(t + 1) * c.dim] }
			add_bias(mut ot, attn.o_bias)
			if layer.post_attn_norm.len > 0 {
				rms_norm_into(ot, layer.post_attn_norm, c.epsilon, norm_options, mut ot)
			}
			if c.parallel_ffn == .none {
				mut xt := unsafe { bx[t * c.dim..(t + 1) * c.dim] }
				simd_add_in_place(mut xt, ot)
			}
		}

		// Pre-FFN normalization (unless parallel_ffn == .attention_input, which reuses bnormed).
		if c.parallel_ffn != .attention_input {
			for t in 0 .. batch {
				xt := unsafe { bx[t * c.dim..(t + 1) * c.dim] }
				mut nt := unsafe { bnormed[t * c.dim..(t + 1) * c.dim] }
				normalize_into(xt, layer.ffn_norm, layer.ffn_norm_bias, c.epsilon, norm_options,
					mut nt)
			}
		}

		// Batched FFN.
		ffn := layer.ffn
		match ffn {
			DenseFfn {
				width := ffn.down.cols
				if isnil(ffn.gate) {
					ensure_f32_buf(mut backend.scratch.batch_up, batch * 2 * width)
					ensure_f32_buf(mut backend.scratch.batch_gate, batch * width)
					mut bfused := unsafe { backend.scratch.batch_up }
					mut bgate := unsafe { backend.scratch.batch_gate }
					backend.project_batch_into(ffn.up, bnormed, batch, mut bfused)!
					for t in 0 .. batch {
						ft := unsafe { bfused[t * 2 * width..(t + 1) * 2 * width] }
						mut gt := unsafe { bgate[t * width..(t + 1) * width] }
						unsafe {
							C.memcpy(gt.data, ft.data, uint(width) * sizeof(f32))
						}
						ut := unsafe { ft[width..] }
						if ffn.use_gelu {
							for i in 0 .. width {
								gt[i] = gelu_with_half_rounding(gt[i]) * ut[i]
							}
						} else {
							silu_fused_mul_in_place(mut gt, ut)
						}
						if ffn.sub_norm.len > 0 {
							rms_norm_into(gt, ffn.sub_norm, ffn.sub_norm_eps, RmsNormOptions{
								round_variance: true
							}, mut gt)
						}
					}
					backend.project_batch_into(ffn.down, bgate, batch, mut bffn_out)!
				} else {
					ensure_f32_buf(mut backend.scratch.batch_gate, batch * width)
					ensure_f32_buf(mut backend.scratch.batch_up, batch * width)
					mut bgate := unsafe { backend.scratch.batch_gate }
					mut bup := unsafe { backend.scratch.batch_up }
					backend.project_batch_into(ffn.gate, bnormed, batch, mut bgate)!
					backend.project_batch_into(ffn.up, bnormed, batch, mut bup)!
					for t in 0 .. batch {
						mut gt := unsafe { bgate[t * width..(t + 1) * width] }
						ut := unsafe { bup[t * width..(t + 1) * width] }
						if ffn.use_gelu {
							for i in 0 .. width {
								gt[i] = gelu_with_half_rounding(gt[i]) * ut[i]
							}
						} else {
							silu_fused_mul_in_place(mut gt, ut)
						}
						if ffn.sub_norm.len > 0 {
							rms_norm_into(gt, ffn.sub_norm, ffn.sub_norm_eps, RmsNormOptions{
								round_variance: true
							}, mut gt)
						}
					}
					backend.project_batch_into(ffn.down, bgate, batch, mut bffn_out)!
				}
			}
			GeluFfn {
				for t in 0 .. batch {
					nt := unsafe { bnormed[t * c.dim..(t + 1) * c.dim] }
					res := ffn.project(nt, mut backend)!
					unsafe {
						C.memcpy(&f32(bffn_out.data) + t * c.dim, res.data, uint(c.dim) * sizeof(f32))
					}
				}
			}
			MoeFfn {
				for t in 0 .. batch {
					nt := unsafe { bnormed[t * c.dim..(t + 1) * c.dim] }
					mut ft := unsafe { bffn_out[t * c.dim..(t + 1) * c.dim] }
					ffn.project_into(nt, c, mut backend, mut ft)!
				}
			}
			Gemma4Moe {
				for t in 0 .. batch {
					nt := unsafe { bnormed[t * c.dim..(t + 1) * c.dim] }
					xt := unsafe { bx[t * c.dim..(t + 1) * c.dim] }
					res := ffn.project(nt, xt, c, mut backend)!
					unsafe {
						C.memcpy(&f32(bffn_out.data) + t * c.dim, res.data, uint(c.dim) * sizeof(f32))
					}
				}
			}
			UngatedFfn {
				for t in 0 .. batch {
					nt := unsafe { bnormed[t * c.dim..(t + 1) * c.dim] }
					res := ffn.project(nt, mut backend)!
					unsafe {
						C.memcpy(&f32(bffn_out.data) + t * c.dim, res.data, uint(c.dim) * sizeof(f32))
					}
				}
			}
		}

		// Post-FFN norm, residual add, output scale, and control vector.
		for t in 0 .. batch {
			mut xt := unsafe { bx[t * c.dim..(t + 1) * c.dim] }
			mut ft := unsafe { bffn_out[t * c.dim..(t + 1) * c.dim] }
			if layer.post_ffn_norm.len > 0 {
				rms_norm_into(ft, layer.post_ffn_norm, c.epsilon, norm_options, mut ft)
			}
			if c.parallel_ffn == .none {
				simd_add_in_place(mut xt, ft)
			} else {
				ot := unsafe { battn_out[t * c.dim..(t + 1) * c.dim] }
				for i in 0 .. c.dim {
					xt[i] += ot[i] + ft[i]
				}
			}
			if scale := layer.output_scale {
				float32.scal_unitary(scale, mut xt)
			}
			if !isnil(backend.control_vector) {
				backend.control_vector.apply(layer_idx, mut xt)
			}
		}
	}

	// 4. Final norm and classifier projection ONLY for tokens that need logits.
	mut logits_indices := []int{cap: batch}
	for t in 0 .. batch {
		if entries[t].need_logits || entries[t].remember {
			logits_indices << t
		}
	}
	mut result := [][]f32{len: batch}
	if logits_indices.len == 0 {
		return result
	}
	vocab := m.classifier.rows
	if logits_indices.len == 1 {
		t := logits_indices[0]
		xt := unsafe { bx[t * c.dim..(t + 1) * c.dim] }
		normalize_into(xt, m.norm, m.norm_bias, c.epsilon, norm_options, mut tmp_dim)
		logits := m.project_logits_scratch(tmp_dim, mut backend)!
		result[t] = logits.clone()
		return result
	}
	// Multiple logits requested (e.g. speculative verify_draft or multi-output decode_batch):
	// pack normalized final embeddings and run ONE batched classifier GEMM.
	n_out := logits_indices.len
	for k, t in logits_indices {
		xt := unsafe { bx[t * c.dim..(t + 1) * c.dim] }
		mut nt := unsafe { bnormed[k * c.dim..(k + 1) * c.dim] }
		normalize_into(xt, m.norm, m.norm_bias, c.epsilon, norm_options, mut nt)
	}
	mut flat_logits := []f32{len: n_out * vocab}
	backend.project_batch_into(m.classifier, unsafe { bnormed[..n_out * c.dim] }, n_out, mut flat_logits)!
	softcap := m.config.gemma.logit_softcap
	inverse_cap := if softcap > 0 { f32(1) / softcap } else { f32(0) }
	for k, t in logits_indices {
		mut row := flat_logits[k * vocab..(k + 1) * vocab].clone()
		add_bias(mut row, m.classifier_bias)
		if softcap > 0 {
			for i, value in row {
				row[i] = softcap * f32(math.tanh(value * inverse_cap))
			}
		}
		result[t] = row
	}
	return result
}
