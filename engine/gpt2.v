module engine

import math

struct GeluFfn {
	up        &WeightMatrix
	up_bias   []f32
	down      &WeightMatrix
	down_bias []f32
	erf_gelu  bool
}

fn load_gpt2_feed_forward(g &Gguf, prefix string, c Config) !FeedForward {
	return load_gelu_feed_forward(g, prefix, c)!
}

fn load_gelu_feed_forward(g &Gguf, prefix string, c Config) !GeluFfn {
	return GeluFfn{
		up:        g.matrix(prefix + 'ffn_up.weight', c.hidden, c.dim)!
		up_bias:   g.vector(prefix + 'ffn_up.bias', c.hidden)!
		down:      g.matrix(prefix + 'ffn_down.weight', c.dim, c.hidden)!
		down_bias: g.vector(prefix + 'ffn_down.bias', c.dim)!
	}
}

fn (ffn &GeluFfn) project(input []f32, mut backend Projector) ![]f32 {
	mut hidden := backend.project(ffn.up, input)!
	add_bias(mut hidden, ffn.up_bias)
	for i, value in hidden {
		hidden[i] = if ffn.erf_gelu { gelu_erf(value) } else { gelu_with_half_rounding(value) }
	}
	mut output := backend.project(ffn.down, hidden)!
	add_bias(mut output, ffn.down_bias)
	return output
}

fn gelu_erf(value f32) f32 {
	return f32(0.5) * value * (1 + f32(math.erf(f64(value * f32(0.7071067811865475)))))
}

// The pinned CPU GELU kernel indexes a binary16 input/output table between
// -10 and 10, including when the graph tensor itself is F32.
fn gelu_with_half_rounding(value f32) f32 {
	if value <= -10 {
		return 0
	}
	if value >= 10 {
		return value
	}
	x := half_to_float(float_to_half(value))
	argument := f32(0.7978845608028654) * x * (1 + f32(0.044715) * x * x)
	result := f32(0.5) * x * (1 + f32(math.tanh(argument)))
	return half_to_float(float_to_half(result))
}

fn load_fused_attention(g &Gguf, prefix string, c Config, has_bias bool, has_qk_norm bool) !AttentionWeights {
	rows := c.q_size + 2 * c.kv_size
	return AttentionWeights{
		wqkv:     g.matrix(prefix + 'attn_qkv.weight', rows, c.dim)!
		qkv_bias: if has_bias { g.vector(prefix + 'attn_qkv.bias', rows)! } else { []f32{} }
		q_norm:   if has_qk_norm {
			g.vector(prefix + 'attn_q_norm.weight', c.head_size)!
		} else {
			[]f32{}
		}
		k_norm:   if has_qk_norm {
			g.vector(prefix + 'attn_k_norm.weight', c.head_size)!
		} else {
			[]f32{}
		}
		wo:       g.matrix(prefix + 'attn_output.weight', c.dim, c.q_size)!
		o_bias:   if has_bias { g.vector(prefix + 'attn_output.bias', c.dim)! } else { []f32{} }
	}
}

fn (layer &AttentionWeights) project_qkv(normed []f32, c Config, mut backend Projector) !([]f32, []f32, []f32) {
	if !isnil(layer.wqkv) {
		mut qkv := backend.project(layer.wqkv, normed)!
		end_key := c.q_size + c.kv_size
		add_bias(mut qkv, layer.qkv_bias)
		mut q := unsafe { qkv[..c.q_size] }
		mut k := unsafe { qkv[c.q_size..end_key] }
		mut v := unsafe { qkv[end_key..] }
		add_bias(mut q, layer.q_bias)
		add_bias(mut k, layer.k_bias)
		add_bias(mut v, layer.v_bias)
		return q, k, v
	}
	mut q := backend.project(layer.wq, normed)!
	mut k := backend.project(layer.wk, normed)!
	mut v := if isnil(layer.wv) { k.clone() } else { backend.project(layer.wv, normed)! }
	add_bias(mut q, layer.q_bias)
	add_bias(mut k, layer.k_bias)
	add_bias(mut v, layer.v_bias)
	return q, k, v
}

fn (layer &AttentionWeights) project_qkv_into(normed []f32, c Config, mut backend ProjectorHandle, mut q []f32, mut k []f32, mut v []f32) ! {
	if !isnil(layer.wqkv) {
		total := c.q_size + 2 * c.kv_size
		ensure_f32_buf(mut backend.scratch.qkv, total)
		mut qkv := unsafe { backend.scratch.qkv }
		backend.project_into(layer.wqkv, normed, mut qkv)!
		add_bias(mut qkv, layer.qkv_bias)
		end_key := c.q_size + c.kv_size
		unsafe {
			C.memcpy(q.data, qkv.data, uint(c.q_size) * sizeof(f32))
			C.memcpy(k.data, &f32(qkv.data) + c.q_size, uint(c.kv_size) * sizeof(f32))
			C.memcpy(v.data, &f32(qkv.data) + end_key, uint(c.kv_size) * sizeof(f32))
		}
		add_bias(mut q, layer.q_bias)
		add_bias(mut k, layer.k_bias)
		add_bias(mut v, layer.v_bias)
		return
	}
	backend.project_into(layer.wq, normed, mut q)!
	backend.project_into(layer.wk, normed, mut k)!
	if isnil(layer.wv) {
		unsafe {
			C.memcpy(v.data, k.data, uint(c.kv_size) * sizeof(f32))
		}
	} else {
		backend.project_into(layer.wv, normed, mut v)!
	}
	add_bias(mut q, layer.q_bias)
	add_bias(mut k, layer.k_bias)
	add_bias(mut v, layer.v_bias)
}

@[direct_array_access]
fn add_bias(mut values []f32, bias []f32) {
	if bias.len == 0 {
		return
	}
	simd_add_in_place(mut values, bias)
}

@[direct_array_access]
fn normalize(x []f32, weight []f32, bias []f32, epsilon f32, options RmsNormOptions) []f32 {
	mut out := []f32{len: x.len}
	normalize_into(x, weight, bias, epsilon, options, mut out)
	return out
}

@[direct_array_access]
fn normalize_into(x []f32, weight []f32, bias []f32, epsilon f32, options RmsNormOptions, mut out []f32) {
	if weight.len > 0 && bias.len == 0 {
		rms_norm_into(x, weight, epsilon, options, mut out)
		return
	}
	mut sum := f64(0)
	for value in x {
		sum += value
	}
	mean := f32(sum) / f32(x.len)
	mut variance := f64(0)
	for i, value in x {
		delta := value - mean
		out[i] = delta
		variance += f64(delta * delta)
	}
	scale := f32(1) / f32(math.sqrt(f32(variance / x.len) + epsilon))
	for i in 0 .. out.len {
		out[i] *= scale
	}
	for i, value in weight {
		out[i] *= value
	}
	add_bias(mut out, bias)
}
