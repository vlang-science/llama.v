module engine

import math

struct GemmaConfig {
	embedding_scale   f32
	query_scale       f32
	attention_cap     f32
	logit_softcap     f32
	local_rope_base   f32
	local_rope_factor f32 = 1
	sliding_window    int
	sliding_layers    []bool
}

fn read_gemma_config(g &Gguf, arch string, c Config, window u32) !GemmaConfig {
	if arch == 'gemma' {
		return GemmaConfig{
			embedding_scale: f32(math.sqrt(c.dim))
			query_scale:     1.0 / f32(math.sqrt(c.head_size))
		}
	}
	is_gemma2 := arch == 'gemma2'
	softcap := if c.bidirectional {
		f32(0)
	} else {
		g.optional[f32]('${arch}.final_logit_softcapping', if is_gemma2 { 30 } else { 0 })!
	}
	attention_cap := if is_gemma2 {
		g.optional[f32]('gemma2.attn_logit_softcapping', 50)!
	} else {
		f32(0)
	}
	if softcap < 0 || (is_gemma2 && (softcap == 0 || attention_cap <= 0))
		|| math.is_nan(softcap) || math.is_inf(softcap, 0)
		|| math.is_nan(attention_cap) || math.is_inf(attention_cap, 0) || window > 262144 {
		return error('invalid ${arch} softcap or attention window')
	}
	mut local_base := if is_gemma2 { c.rope_base } else { f32(10000) }
	mut sliding := []bool{}
	if window > 0 || c.bidirectional {
		local_base = g.optional[f32]('${arch}.rope.freq_base_swa', local_base)!
		if local_base <= 0 || math.is_nan(local_base) || math.is_inf(local_base, 0) {
			return error('invalid ${arch} local RoPE base')
		}
		sliding = if c.embedding_gemma2.layers.len > 0 {
			c.embedding_gemma2.local_layers
		} else {
			gemma_sliding_layers(g, arch, c.layers)!
		}
	}
	// The 27B configurations use the hidden width per head as their scale.
	scale_width := if (is_gemma2 && c.layers == 46) || (arch == 'gemma3' && c.layers == 62) {
		c.dim / c.heads
	} else {
		c.head_size
	}
	if scale_width == 0 {
		return error('invalid ${arch} attention scale width')
	}
	return GemmaConfig{
		embedding_scale:   f32(math.sqrt(c.dim))
		query_scale:       if c.embedding_gemma2.layers.len > 0 {
			f32(1)
		} else {
			1.0 / f32(math.sqrt(scale_width))
		}
		attention_cap:     attention_cap
		logit_softcap:     softcap
		local_rope_base:   local_base
		local_rope_factor: if is_gemma2 { c.rope_factor } else { f32(1) }
		sliding_window:    int(window)
		sliding_layers:    sliding
	}
}

fn gemma_sliding_layers(g &Gguf, arch string, layers int) ![]bool {
	key := '${arch}.attention.sliding_window_pattern'
	if pattern := g.meta[key] {
		if pattern is []bool {
			return []bool{len: layers, init: index < pattern.len && pattern[index]}
		}
	}
	period := g.optional[u32](key, if arch == 'gemma2' { 2 } else { 6 })!
	return []bool{len: layers, init: period == 0 || u32(index) % period != period - 1}
}

fn (config GemmaConfig) window_at(layer int) int {
	return if config.sliding_layers.len > 0 && config.sliding_layers[layer] {
		config.sliding_window
	} else {
		0
	}
}

struct QkvBiases {
	qkv []f32
	q   []f32
	k   []f32
	v   []f32
}

fn qkv_biases(g &Gguf, prefix string, c Config, fused bool) !QkvBiases {
	fused_name := prefix + 'attn_qkv.bias'
	if fused && fused_name in g.tensors {
		return QkvBiases{ qkv: g.vector(fused_name, c.q_size + 2 * c.kv_size)! }
	}
	return QkvBiases{
		q: optional_vector(g, prefix + 'attn_q.bias', c.q_size)!
		k: optional_vector(g, prefix + 'attn_k.bias', c.kv_size)!
		v: optional_vector(g, prefix + 'attn_v.bias', c.kv_size)!
	}
}

fn optional_vector(g &Gguf, name string, width int) ![]f32 {
	return if name in g.tensors { g.vector(name, width)! } else { []f32{} }
}
