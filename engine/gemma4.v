module engine

import math
import vsl.float.float32

struct Gemma4LayerShape {
	attention     EncoderAttentionShape
	hidden        int
	expert_hidden int
	cache_source  int
	cache_offset  int
}

struct Gemma4Config {
	layers      []Gemma4LayerShape
	kv_layers   int
	cache_width int
	input_width int
	local_rope  int
}

struct Gemma4InputWeights {
	tokens     &WeightMatrix = unsafe { nil }
	projection &WeightMatrix = unsafe { nil }
	norm       []f32
}

fn (model &Model) causal_gemma4_media() bool {
	// The pinned decoder uses causal attention for Gemma 4 E2B and E4B media rows.
	return model.arch == 'gemma4' && model.config.dim in [1536, 2560]
}

fn read_gemma4_config(g &Gguf) !Config {
	dim := g.value[u32]('gemma4.embedding_length')!
	layers := g.value[u32]('gemma4.block_count')!
	context := g.value[u32]('gemma4.context_length')!
	input_width := g.value[u32]('gemma4.embedding_length_per_layer_input')!
	shared := g.optional[u32]('gemma4.attention.shared_kv_layers', 0)!
	epsilon := g.value[f32]('gemma4.attention.layer_norm_rms_epsilon')!
	if dim == 0 || dim > 8192 || layers < 2 || layers > 128 || shared > layers - 2
		|| context == 0 || context > 262144 || input_width > 8192 || !valid_gemma4_positive(epsilon) {
		return error('invalid Gemma 4 decoder dimensions')
	}
	experts := g.optional[u32]('gemma4.expert_count', 0)!
	used := g.optional[u32]('gemma4.expert_used_count', 0)!
	if experts > 256 || used > experts || (experts > 0 && used == 0)
		|| g.optional[u32]('gemma4.expert_group_count', 0)! > 1 {
		return error('invalid Gemma 4 routed expert configuration')
	}
	if g.optional[string]('gemma4.rope.scaling.type', 'none')! != 'none' {
		return error('unsupported Gemma 4 RoPE scaling')
	}
	window := g.value[u32]('gemma4.attention.sliding_window')!
	local := g.value[[]bool]('gemma4.attention.sliding_window_pattern')!
	global_base := g.optional[f32]('gemma4.rope.freq_base', 10000)!
	local_base := g.optional[f32]('gemma4.rope.freq_base_swa', 10000)!
	softcap := g.optional[f32]('gemma4.final_logit_softcapping', 0)!
	if local.len != int(layers) || window > 262144 || (window == 0 && local.any(it))
		|| !valid_gemma4_positive(global_base) || !valid_gemma4_positive(local_base) || softcap < 0
		|| math.is_nan(softcap) || math.is_inf(softcap, 0) {
		return error('invalid Gemma 4 sliding window, RoPE base or softcap')
	}
	head := g.value[u32]('gemma4.attention.key_length')!
	local_head := g.value[u32]('gemma4.attention.key_length_swa')!
	rope := g.optional[u32]('gemma4.rope.dimension_count', head)!
	local_rope := g.optional[u32]('gemma4.rope.dimension_count_swa', local_head)!
	if head != g.value[u32]('gemma4.attention.value_length')!
		|| local_head != g.value[u32]('gemma4.attention.value_length_swa')!
		|| head == 0 || head > 8192 || local_head == 0 || local_head > 8192 || head % 2 != 0
		|| local_head % 2 != 0 || rope == 0 || rope > head || rope % 2 != 0 || local_rope == 0
		|| local_rope > local_head || local_rope % 2 != 0 {
		return error('invalid Gemma 4 attention head or rotary dimensions')
	}
	heads := layer_attention_counts(g, 'gemma4.attention.head_count', int(layers), [])!
	kv_heads := layer_attention_counts(g, 'gemma4.attention.head_count_kv', int(layers), heads)!
	hidden := layer_attention_counts(g, 'gemma4.feed_forward_length', int(layers), [])!
	expert_hidden := if experts > 0 {
		layer_attention_counts(g, 'gemma4.expert_feed_forward_length', int(layers), [])!
	} else {
		[]u32{len: int(layers)}
	}
	owners := int(layers - shared)
	mut shapes := []Gemma4LayerShape{cap: int(layers)}
	mut cache_width := 0
	for i in 0 .. int(layers) {
		width := if local[i] { local_head } else { head }
		rotary := if local[i] { local_rope } else { rope }
		if heads[i] == 0 || kv_heads[i] == 0 || heads[i] % kv_heads[i] != 0 || hidden[i] == 0
			|| hidden[i] > 32768 || expert_hidden[i] > 32768
			|| u64(width) * heads[i] * dim > u64(f32_weight_byte_limit) / 4 {
			return error('invalid Gemma 4 shape in layer ${i}')
		}
		mut offset := cache_width
		mut source := i
		if i < owners {
			row_width := int(u64(width) * kv_heads[i])
			if row_width > max_int - cache_width {
				return error('Gemma 4 KV row widths exceed the supported range')
			}
			cache_width += row_width
		} else {
			source = owners - if local[i] { 2 } else { 1 }
			if local[i] != local[source] || kv_heads[i] != kv_heads[source] {
				return error('invalid Gemma 4 shared KV source for layer ${i}')
			}
			offset = shapes[source].cache_offset
		}
		shapes << Gemma4LayerShape{
			attention:     EncoderAttentionShape{int(heads[i]), int(kv_heads[i]), int(width), int(rotary)}
			hidden:        int(hidden[i])
			expert_hidden: int(expert_hidden[i])
			cache_source:  source
			cache_offset:  offset
		}
	}
	return Config{
		dim:          int(dim)
		layers:       int(layers)
		context:      int(context)
		pooling:      g.optional[u32]('gemma4.pooling_type', 0)!
		epsilon:      epsilon
		rope_width:   int(rope)
		rope_base:    global_base
		rope_layout:  .split_half
		expert_count: int(experts)
		experts_used: int(used)
		expert_scale: 1
		gemma:        GemmaConfig{
			embedding_scale: math.sqrtf(f32(dim))
			query_scale:     1
			logit_softcap:   softcap
			local_rope_base: local_base
			sliding_window:  int(window)
			sliding_layers:  local
		}
		gemma4:       Gemma4Config{
			layers:      shapes
			kv_layers:   owners
			cache_width: cache_width
			input_width: int(input_width)
			local_rope:  int(local_rope)
		}
	}
}

fn valid_gemma4_positive(value f32) bool {
	return value > 0 && !math.is_inf(value, 0)
}

fn (shape Gemma4LayerShape) layer_config(c Config) Config {
	a := shape.attention
	return Config{
		...c
		heads:      a.heads
		kv_heads:   a.kv_heads
		head_size:  a.head_size
		q_size:     a.heads * a.head_size
		kv_size:    a.kv_heads * a.head_size
		rope_width: a.rope_width
		hidden:     shape.hidden
	}
}

fn load_gemma4_model(g &Gguf, c Config, tokenizer Tokenizer, options ModelOptions, budget ModelOptions) !Model {
	vocabulary := tokenizer.tokens.len
	embedding := g.matrix('token_embd.weight', vocabulary, c.dim)!
	has_output := 'output.weight' in g.tensors
	classifier := if has_output { g.matrix('output.weight', vocabulary, c.dim)! } else { embedding }
	norm := g.vector('output_norm.weight', c.dim)!
	factors := g.vector('rope_freqs.weight', c.rope_width / 2)!
	if factors.any(!valid_gemma4_positive(it)) {
		return error('invalid Gemma 4 proportional RoPE frequency factor')
	}
	width := c.gemma4.input_width
	inputs := if width > 0 {
		Gemma4InputWeights{
			tokens:     g.matrix('per_layer_token_embd.weight', vocabulary, width * c.layers)!
			projection: g.matrix('per_layer_model_proj.weight', width * c.layers, c.dim)!
			norm:       g.vector('per_layer_proj_norm.weight', width)!
		}
	} else {
		Gemma4InputWeights{}
	}
	mut expected_count := 3 + int(has_output) + 3 * int(width > 0)
	mut layers := []Layer{cap: c.layers}
	for i, shape in c.gemma4.layers {
		prefix := 'blk.${i}.'
		layer_config := shape.layer_config(c)
		attention, attention_tensors := load_gemma4_attention(g, prefix, layer_config, shape.cache_source == i)!
		ffn, ffn_tensors := load_gemma4_ffn(g, prefix, layer_config, shape.expert_hidden)!
		scale_name := prefix + 'layer_output_scale.weight'
		scale := if scale_name in g.tensors { ?f32(g.vector(scale_name, 1)![0]) } else { none }
		if value := scale {
			if math.is_nan(value) || math.is_inf(value, 0) {
				return error('invalid ${scale_name}')
			}
		}
		expected_count += 4 + attention_tensors + ffn_tensors + int(scale != none) + 3 * int(width > 0)
		layers << Layer{
			attn_norm:       g.vector(prefix + 'attn_norm.weight', c.dim)!
			post_attn_norm:  g.vector(prefix + 'post_attention_norm.weight', c.dim)!
			window:          c.gemma.window_at(i)
			attention:       attention
			ffn_norm:        g.vector(prefix + 'ffn_norm.weight', c.dim)!
			post_ffn_norm:   g.vector(prefix + 'post_ffw_norm.weight', c.dim)!
			ffn:             ffn
			input_embedding: if width > 0 {
				read_per_layer_embedding(g, prefix, c.dim, width, 1)!
			} else {
				PerLayerEmbedding{}
			}
			output_scale:    scale
		}
	}
	if g.tensors.len != expected_count {
		return error('model contains tensors outside the supported Gemma 4 layout')
	}
	mut shapes := map[string][]int{}
	for name, tensor in g.tensors {
		shapes[name] = tensor.shape
	}
	return Model{
		arch:                'gemma4'
		config:              c
		tokenizer:           tokenizer
		embedding:           embedding
		norm:                norm
		classifier:          classifier
		gemma4_inputs:       inputs
		gemma4_rope_factors: factors
		layers:              layers
		options:             options
		shapes:              shapes
		lora_budget:         budget
	}
}

fn load_gemma4_attention(g &Gguf, prefix string, c Config, owns_cache bool) !(AttentionWeights, int) {
	is_fused := prefix + 'attn_qkv.weight' in g.tensors
	has_value := owns_cache && !is_fused && prefix + 'attn_v.weight' in g.tensors
	return AttentionWeights{
		wq:     if is_fused {
			unsafe { nil }
		} else {
			g.matrix(prefix + 'attn_q.weight', c.q_size, c.dim)!
		}
		wqkv:   if is_fused {
			g.matrix(prefix + 'attn_qkv.weight', c.q_size + 2 * c.kv_size, c.dim)!
		} else {
			unsafe { nil }
		}
		wk:     if owns_cache && !is_fused {
			g.matrix(prefix + 'attn_k.weight', c.kv_size, c.dim)!
		} else {
			unsafe { nil }
		}
		wv:     if has_value {
			g.matrix(prefix + 'attn_v.weight', c.kv_size, c.dim)!
		} else {
			unsafe { nil }
		}
		wo:     g.matrix(prefix + 'attn_output.weight', c.dim, c.q_size)!
		q_norm: g.vector(prefix + 'attn_q_norm.weight', c.head_size)!
		k_norm: if owns_cache {
			g.vector(prefix + 'attn_k_norm.weight', c.head_size)!
		} else {
			[]f32{}
		}
	}, 3 + int(owns_cache) + int(owns_cache && !is_fused) + int(has_value)
}

fn (m &Model) gemma4_angles(position int) ([]f32, []f32, []f32, []f32) {
	c := m.config
	cosine, sine := ggml_rope_angles(c.rope_width, c.rope_base, 1, position,
		frequency_factors: m.gemma4_rope_factors
	)
	local_cosine, local_sine := ggml_rope_angles(c.gemma4.local_rope, c.gemma.local_rope_base,
		1, position)
	return cosine, sine, local_cosine, local_sine
}

fn (m &Model) rotate_gemma4_cache(mut data []f32, row int, stride int, shift int) {
	if shift == 0 {
		return
	}
	cosine, sine, local_cosine, local_sine := m.gemma4_angles(shift)
	for i, shape in m.config.gemma4.layers {
		width := m.config.cache_layer_width(i)
		if width == 0 {
			continue
		}
		start := shape.cache_offset * stride + row * width
		mut keys := unsafe { data[start..start + width] }
		if m.layers[i].window > 0 {
			rotate(mut keys, shape.attention.head_size, .split_half, local_cosine, local_sine)
		} else {
			rotate(mut keys, shape.attention.head_size, .split_half, cosine, sine)
		}
	}
}

fn (weights Gemma4InputWeights) inputs(x []f32, token int, c Config, mut backend ProjectorHandle) ![]f32 {
	if isnil(weights.tokens) {
		return []f32{}
	}
	row := backend.embedding(weights.tokens, token)!
	mut projected := backend.project(weights.projection, x)!
	inverse_root_two := f32(1) / math.sqrtf(2)
	embedding_scale := math.sqrtf(f32(c.gemma4.input_width)) * inverse_root_two
	projection_scale := f32(1) / c.gemma.embedding_scale
	proj_eps := c.epsilon / (projection_scale * projection_scale)
	width := c.gemma4.input_width
	for start := 0; start < projected.len; start += width {
		scale := ggml_rms_scale(projected[start..start + width], proj_eps)
		for i, weight in weights.norm {
			j := start + i
			projected[j] = projected[j] * scale * (weight * inverse_root_two) + row[j] * embedding_scale
		}
	}
	return projected
}

fn (weights &AttentionWeights) gemma4_cached_query(normed []f32, c Config, owns_cache bool, offset int, cosine []f32, sine []f32, mut cache KvCache, mut backend ProjectorHandle) ![]f32 {
	if !owns_cache && isnil(weights.wqkv) {
		return backend.project(weights.wq, normed)
	}
	query, mut key, mut value := weights.project_qkv(normed, c, mut backend)!
	if owns_cache {
		rms_norm_heads(mut key, weights.k_norm, c.epsilon, round_variance: true)
		for start := 0; start < value.len; start += c.head_size {
			mut head := unsafe { value[start..start + c.head_size] }
			float32.scal_unitary(ggml_rms_scale(head, c.epsilon), mut head)
		}
		rotate(mut key, c.head_size, .split_half, cosine, sine)
		cache.write_kv(offset, key, value)
	}
	return query
}

fn (m &Model) forward_gemma4(mut x []f32, token int, position int, capacity int, need_output bool, mut cache KvCache, mut backend ProjectorHandle) ![]f32 {
	c := m.config
	norm_options := RmsNormOptions{ round_variance: true }
	cosine, sine, local_cosine, local_sine := m.gemma4_angles(cache.logical_position(position))
	inputs := m.gemma4_inputs.inputs(x, token, c, mut backend)!
	stride, row := if isnil(cache.shared) {
		capacity, position
	} else {
		cache.shared.capacity, cache.shared_rows[position]
	}
	// Rows with no requested output only need the layers that populate the cache.
	limit := if need_output { m.layers.len } else { c.gemma4.kv_layers }
	for i in 0 .. limit {
		layer := m.layers[i]
		shape := c.gemma4.layers[i]
		layer_config := shape.layer_config(c)
		cs, sn := if layer.window > 0 { local_cosine, local_sine } else { cosine, sine }
		normed := rms_norm(x, layer.attn_norm, c.epsilon, norm_options)
		base := shape.cache_offset * stride
		weights := layer.attention
		mut query := weights.gemma4_cached_query(normed, layer_config, shape.cache_source == i,
			base + row * layer_config.kv_size, cs, sn, mut cache, mut backend)!
		rms_norm_heads(mut query, weights.q_norm, c.epsilon, norm_options)
		rotate(mut query, layer_config.head_size, .split_half, cs, sn)
		out := weights.project_cached(query, [], layer_config, position, position + 1, base,
			layer.window, cache, mut backend)!
		width := c.gemma4.input_width
		layer.finish(mut x, out, c, i, norm_options, inputs[i * width..(i + 1) * width], normed,
			mut backend)!
	}
	return if need_output { rms_norm(x, m.norm, c.epsilon, norm_options) } else { []f32{} }
}
