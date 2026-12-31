module engine

import os
import math
import vtl

fn test_edited_sliding_window_masks_by_position() {
	config := Config{ heads: 1, kv_heads: 1, head_size: 1, q_size: 1, kv_size: 1 }
	cells := [CacheCell{ position: 8 }, CacheCell{ position: 3 }, CacheCell{ position: 9 }]
	result := attention([f32(1)], [f32(0), 0, 0], [f32(2), 20, 4], config, 2,
		cells:          cells
		first_position: 8
	)
	assert result == [f32(3)]
}

fn test_rope_pairs_within_each_head() {
	mut interleaved := [f32(1), 2, 3, 4, 5, 6, 7, 8]
	mut split_half := interleaved.clone()
	cosine := [f32(0), 1]
	sine := [f32(1), 0]
	rotate(mut interleaved, 4, .interleaved, cosine, sine)
	rotate(mut split_half, 4, .split_half, cosine, sine)
	assert interleaved == [f32(-2), 1, 3, 4, -6, 5, 7, 8]
	assert split_half == [f32(-3), 2, 1, 4, -7, 6, 5, 8]
}

fn test_gemma4_shared_cache_uses_the_matching_attention_width() ! {
	g := Gguf{
		meta: {
			'gemma4.embedding_length':                 Metadata(u32(16))
			'gemma4.block_count':                      u32(4)
			'gemma4.context_length':                   u32(32)
			'gemma4.embedding_length_per_layer_input': u32(4)
			'gemma4.attention.shared_kv_layers':       u32(2)
			'gemma4.attention.layer_norm_rms_epsilon': f32(0.000001)
			'gemma4.attention.sliding_window':         u32(8)
			'gemma4.attention.sliding_window_pattern': [true, false, true, false]
			'gemma4.attention.key_length':             u32(8)
			'gemma4.attention.value_length':           u32(8)
			'gemma4.attention.key_length_swa':         u32(4)
			'gemma4.attention.value_length_swa':       u32(4)
			'gemma4.attention.head_count':             u32(4)
			'gemma4.attention.head_count_kv':          [u32(2), 1, 2, 1]
			'gemma4.feed_forward_length':              [u32(32), 32, 64, 64]
		}
	}
	c := read_config(&g, 'gemma4')!
	assert c.gemma4.layers.map(it.cache_source) == [0, 1, 0, 1]
	assert c.gemma4.layers.map(it.cache_offset) == [0, 8, 0, 8]
	assert c.gemma4.layers.map(it.hidden) == [32, 32, 64, 64]
	assert c.gemma4.cache_width == 16
	cache := new_cache(c, 32, cache_byte_limit)!
	assert cache.keys.len == 32 * 16 && cache.values.len == cache.keys.len
	for kind in [GpuKvType.fp16, .q8_0] {
		mut compact := new_cache(c, 32, cache_byte_limit, kv_type: kind)!
		assert compact.packed_offsets.len == 2
		for owner in 0 .. 2 {
			layer := c.gemma4.layers[owner]
			shape := layer.layer_config(c)
			values := []f32{len: shape.kv_size, init: f32(owner + 1)}
			compact.write_kv(layer.cache_offset * 32, 0, shape, values, values)!
			shared := c.gemma4.layers[owner + 2]
			row := compact.packed_offset(shared.cache_offset * 32, 0, shared.layer_config(c))
			assert compact.packed[row] != 0
		}
		assert compact.packed.len == 32 * (c.layer_kv_words(0, kind) + c.layer_kv_words(1, kind))
	}
	mut invalid_meta := g.meta.clone()
	invalid_meta['gemma4.attention.head_count_kv'] = [u32(2), 1, 1, 1]
	bad := Gguf{ meta: invalid_meta }
	if _ := read_config(&bad, 'gemma4') {
		assert false, 'accepted shared KV with a different head count'
	}
}

fn test_qwen3_moe_uses_expert_and_attention_widths() ! {
	g := Gguf{
		meta: {
			'qwen3moe.embedding_length':                 Metadata(u32(4))
			'qwen3moe.feed_forward_length':              u32(24)
			'qwen3moe.expert_feed_forward_length':       u32(16)
			'qwen3moe.attention.head_count':             u32(2)
			'qwen3moe.attention.head_count_kv':          u32(1)
			'qwen3moe.attention.key_length':             u32(4)
			'qwen3moe.attention.value_length':           u32(4)
			'qwen3moe.block_count':                      u32(1)
			'qwen3moe.context_length':                   u32(32)
			'qwen3moe.attention.layer_norm_rms_epsilon': f32(0.000001)
			'qwen3moe.expert_count':                     u32(8)
			'qwen3moe.expert_used_count':                u32(2)
		}
	}
	c := read_config(&g, 'qwen3moe')!
	assert c.hidden == 16 && c.q_size == 8 && c.kv_size == 4
	assert c.expert_count == 8 && c.experts_used == 2
	assert c.rope_layout == .split_half
	query := []f32{len: c.q_size}
	keys := []f32{len: c.kv_size}
	values := [f32(1), 2, 3, 4]
	assert attention(query, keys, values, c, 0) == [f32(1), 2, 3, 4, 1, 2, 3, 4]
}

fn test_qk_norm_uses_each_heads_own_rms() {
	mut heads := [f32(2), -2, 4, 4]
	rms_norm_heads(mut heads, [f32(2), 3], 0)
	assert heads == [f32(2), -3, 2, 3]
}

fn test_bitnet_normalizes_before_attention_output_and_ffn_down() ! {
	mix := &WeightMatrix{
		rows:  2
		cols:  2
		dense: vtl.from_array([f32(0), 1, 3, 0], [
			2,
			2,
		])!
	}
	unit := &WeightMatrix{
		rows:  2
		cols:  2
		dense: vtl.from_array([f32(1), 0, 0, 1], [
			2,
			2,
		])!
	}
	scale := [f32(2), 5]
	attention := AttentionWeights{ wo: mix, sub_norm: scale }
	ffn := DenseFfn{ gate: unit, up: unit, down: mix, sub_norm: scale }
	config := Config{ heads: 1, kv_heads: 1, head_size: 2, q_size: 2, kv_size: 2 }
	cache := KvCache{ keys: [f32(0), 0], values: [f32(1), 0] }
	mut backend := Projector(CpuProjector{})
	attended := attention.project_cached([f32(0), 0], [], config, 0, 1, 0, 0, &cache, mut backend)!
	assert attended[0] == 0
	assert math.abs(attended[1] - 6 * math.sqrtf(2)) < 0.00001

	result := ffn.project([f32(1), -1], mut backend)!
	gate_one := 1 / (1 + math.exp(-1))
	gate_two := 1 / (1 + math.exp(1))
	rms := math.sqrt((gate_one * gate_one + gate_two * gate_two) / 2)
	assert math.abs(result[0] - 5 * gate_two / rms) < 0.00001
	assert math.abs(result[1] - 6 * gate_one / rms) < 0.00001
}

fn test_partial_rope_leaves_the_tail_untouched() {
	mut head := [f32(1), 2, 3, 4, 5, 6, 7, 8]
	rotate(mut head, head.len, .split_half, [f32(0), 1], [f32(1), 0])
	assert head == [f32(-3), 2, 1, 4, 5, 6, 7, 8]
}

fn test_partial_rope_frequencies_use_the_rotated_width() {
	c := Config{ head_size: 8, rope_width: 4, rope_base: 100 }
	frequencies := c.rope_frequencies()
	assert frequencies.len == 2
	assert frequencies[0] == 1
	assert math.abs(frequencies[1] - 0.1) < 1e-12
}

fn test_qwen3_asr_text_mrope_uses_zero_for_unassigned_frequency_pairs() ! {
	g := Gguf{
		meta: {
			'qwen3vl.rope.dimension_sections': Metadata([u32(24), 20, 20, 0])
		}
	}
	config := read_qwen3vl_config(&g, 128, 28)!
	assert config.rope_axes.len == 64
	assert config.rope_axes[..61].all(it < 3)
	assert config.rope_axes[61..64] == [3, 3, 0]
	cosine, sine := config.angles(1000000, mrope_text_position(30000))
	assert cosine[61..63] == [f32(1), 1]
	assert sine[61..63] == [f32(0), 0]
	assert sine[63] != 0
}

fn test_gemma3_window_keeps_exactly_the_latest_tokens() ! {
	zero := &WeightMatrix{ rows: 2, cols: 2, dense: vtl.zeros[f32]([2, 2]) }
	unit := &WeightMatrix{
		rows:  2
		cols:  2
		dense: vtl.from_array([f32(1), 0, 0, 1], [
			2,
			2,
		])!
	}
	layer := AttentionWeights{ wq: zero, wk: zero, wv: unit, wo: unit }
	config := Config{ heads: 1, kv_heads: 1, head_size: 2, q_size: 2, kv_size: 2 }
	mut cache := KvCache{
		keys:   []f32{len: 6}
		values: [f32(100), 0, 2, 2, 0, 0]
	}
	mut backend := Projector(CpuProjector{})
	window := layer.project([f32(4), 8], config, 2, 3, 0, 2, [], [], mut cache, mut backend)!
	global := layer.project([f32(4), 8], config, 2, 3, 0, 0, [], [], mut cache, mut backend)!
	assert window == [f32(3), 5]
	assert math.abs(global[0] - f32(106.0 / 3)) < 0.0001
	assert math.abs(global[1] - f32(10.0 / 3)) < 0.0001
}

fn test_gemma3_sliding_layer_pattern_defaults_and_overrides() ! {
	default_layers := gemma_sliding_layers(&Gguf{}, 'gemma3', 8)!
	assert default_layers == [true, true, true, true, true, false, true, true]
	period := Gguf{
		meta: {
			'gemma3.attention.sliding_window_pattern': Metadata(u32(2))
		}
	}
	periodic := gemma_sliding_layers(&period, 'gemma3', 5)!
	assert periodic == [true, false, true, false, true]
	explicit := Gguf{
		meta: {
			'gemma3.attention.sliding_window_pattern': Metadata([false, true])
		}
	}
	configured := gemma_sliding_layers(&explicit, 'gemma3', 3)!
	assert configured == [false, true, false]
}

fn test_gemma_attention_uses_the_full_context() ! {
	g := Gguf{
		meta: {
			'gemma.embedding_length':                 Metadata(u32(2048))
			'gemma.feed_forward_length':              Metadata(u32(16384))
			'gemma.block_count':                      Metadata(u32(18))
			'gemma.context_length':                   Metadata(u32(8192))
			'gemma.attention.head_count':             Metadata(u32(8))
			'gemma.attention.head_count_kv':          Metadata(u32(1))
			'gemma.attention.layer_norm_rms_epsilon': Metadata(f32(0.000001))
			'gemma.attention.sliding_window':         Metadata(u32(8))
			'gemma.final_logit_softcapping':          Metadata(f32(4))
		}
	}
	c := read_config(&g, 'gemma')!
	assert c.gemma.embedding_scale == f32(math.sqrt(2048))
	assert c.gemma.query_scale == 0.0625
	assert c.gemma.window_at(0) == 0 && c.gemma.window_at(17) == 0
	assert c.gemma.attention_cap == 0 && c.gemma.logit_softcap == 0
}

fn test_gemma2_attention_defaults_and_softcap() ! {
	config := Config{
		dim:         2304
		heads:       8
		head_size:   256
		layers:      26
		rope_base:   20000
		rope_factor: 2
	}
	gemma := read_gemma_config(&Gguf{}, 'gemma2', config, 4096)!
	assert gemma.embedding_scale == 48
	assert gemma.query_scale == 0.0625
	assert gemma.local_rope_base == config.rope_base
	assert gemma.local_rope_factor == config.rope_factor
	assert gemma.attention_cap == 50 && gemma.logit_softcap == 30
	assert gemma.window_at(0) == 4096 && gemma.window_at(1) == 0
	assert gemma.window_at(24) == 4096 && gemma.window_at(25) == 0

	large := read_gemma_config(&Gguf{}, 'gemma2', Config{
		...config
		dim:       4608
		heads:     32
		head_size: 128
		layers:    46
	}, 4096)!
	assert large.query_scale == 1.0 / f32(12)

	capped := attention([f32(3), 0], [f32(0), 1, 2, 1], [f32(0), 0, 1, 0], Config{
		heads:     1
		kv_heads:  1
		head_size: 2
		q_size:    2
		kv_size:   2
		gemma:     GemmaConfig{ query_scale: 1, attention_cap: 2 }
	}, 1)
	expected := f32(1.0 / (1 + math.exp(-2 * math.tanh(3))))
	assert math.abs(capped[0] - expected) < 0.00001
}

fn test_fused_attention_applies_separate_query_key_value_biases() ! {
	weights := &WeightMatrix{
		rows:  4
		cols:  2
		dense: vtl.zeros[f32]([4, 2])
	}
	layer := AttentionWeights{
		wqkv:   weights
		q_bias: [f32(1), 2]
		k_bias: [f32(3)]
		v_bias: [f32(4)]
	}
	mut backend := Projector(CpuProjector{})
	q, k, value := layer.project_qkv([f32(0), 0], Config{ q_size: 2, kv_size: 1 }, mut backend)!
	assert q == [f32(1), 2]
	assert k == [f32(3)]
	assert value == [f32(4)]
}

fn test_sentencepiece_partitions_user_defined_and_control_pieces() ! {
	g := Gguf{
		meta: {
			'tokenizer.ggml.model':            Metadata('llama')
			'tokenizer.ggml.tokens':           ['<unk>', '<bos>', '<eos>', 'x', 'xy', 'yzz', '\n',
				'\n\n', '</s>', '▁']
			'tokenizer.ggml.token_type':       [i32(2), 3, 3, 1, 4, 4, 4, 4, 4, 1]
			'tokenizer.ggml.scores':           []f32{len: 10}
			'tokenizer.ggml.add_space_prefix': false
		}
	}
	tokenizer := new_tokenizer(&g)!
	with_control := tokenizer.encode('xyzz\n\n</s>', 10)!
	assert with_control == [1, 3, 5, 7, 8]
	without_control := tokenizer.encode_text('xyzz\n\n</s>', 16, false, false)!
	assert without_control == [3, 5, 7, 0, 0, 0, 0]
	assert tokenizer.piece(7) == '\n\n'
	assert tokenizer.piece(8) == ''
	assert tokenizer.is_end(8)
}

fn test_phi3_sentencepiece_strips_ascii_space_after_turn_markers() ! {
	g := Gguf{
		meta: {
			'general.name':                    Metadata('Phi3')
			'tokenizer.ggml.model':            'llama'
			'tokenizer.ggml.tokens':           ['<unk>', '<s>', '</s>', '<|user|>', 'x', '\n',
				'▁']
			'tokenizer.ggml.token_type':       [i32(2), 3, 3, 3, 1, 1, 1]
			'tokenizer.ggml.scores':           []f32{len: 7}
			'tokenizer.ggml.add_space_prefix': false
		}
	}
	tokenizer := new_tokenizer(&g)!
	turn := tokenizer.encode('<|user|> \t\r\nx</s>\nx', 8)!
	bos := tokenizer.encode('<s>\nx', 8)!
	assert turn == [1, 3, 4, 2, 4]
	assert bos == [1, 1, 5, 4]
}

fn test_phi3_fused_swiglu_uses_the_first_half_as_the_gate() ! {
	fused := &WeightMatrix{
		rows:  4
		cols:  2
		dense: vtl.from_array([f32(1), 0, 0, 1, 0, 2, -2, 0], [4, 2])!
	}
	down := &WeightMatrix{
		rows:  2
		cols:  2
		dense: vtl.from_array([f32(1), 0, 0, 1], [2, 2])!
	}
	ffn := DenseFfn{ up: fused, down: down }
	mut backend := Projector(CpuProjector{})
	output := ffn.project([f32(2), -3], mut backend)!
	assert math.abs(output[0] - f32(-12) * sigmoid(2)) < 0.00001
	assert math.abs(output[1] - f32(12) * sigmoid(-3)) < 0.00001
}

fn test_delta_state_tracks_previous_tokens() {
	mut state := [f32(4), 2, 0, 0]
	mut out := [f32(0), 0]
	delta_step([f32(1), 0], [f32(1), 0], [f32(0), 4], 0.5, 0.5, mut state, mut out)
	assert state == [f32(1), 2.5, 0, 0]
	assert out == [f32(1), 2.5]
}

fn test_depthwise_convolution_keeps_separate_channel_history() {
	weights := [f32(1), 2, 3, 4, 5, 6]
	mut history := []f32{len: 4}
	mut first := [f32(1), 2]
	depthwise_convolve(mut first, weights, 3, mut history)
	assert first == [f32(3), 12]
	mut second := [f32(3), 4]
	depthwise_convolve(mut second, weights, 3, mut history)
	assert second == [f32(11), 34]
	mut third := [f32(5), 6]
	depthwise_convolve(mut third, weights, 3, mut history)
	assert third == [f32(22), 64]
}

fn test_bundled_model_matches_llama_cpp_greedy_generation() ! {
	mut mapping := map_model(os.join_path(@VMODROOT, 'models', 'stories260K.gguf'), model_byte_limit)!
	defer {
		mapping.close()
	}
	g := read_gguf_region(mapping.data, mapping.size)!
	model := load_model(&g, ModelOptions{})!
	prompt := model.tokenizer.encode('Once upon a time', 16)!
	steps := 8
	context := prompt.len + steps - 1
	mut cache := new_cache(model.config, context, cache_byte_limit)!
	mut backend := ProjectorHandle{ projector: CpuProjector{} }
	mut logits := []f32{}
	for position, id in prompt {
		logits = model.forward(id, position, context, position == prompt.len - 1, mut cache, mut backend)!
	}
	mut completion := ''
	for i in 0 .. steps {
		id := sample(mut logits, 0)!
		assert !model.tokenizer.is_end(id)
		completion += model.tokenizer.piece(id)
		if i + 1 < steps {
			logits = model.forward(id, prompt.len + i, context, true, mut cache, mut backend)!
		}
	}
	assert completion == ', there was a little girl'
}

fn test_weight_budget_keeps_quantized_matrices_packed_on_vulkan() ! {
	// Each matrix can be decoded individually, but both exceed the F32 budget together.
	count := f32_weight_byte_limit / 8 + 2 * quant_block_size
	matrix := TensorInfo{
		shape: [quant_block_size, count / (2 * quant_block_size), 2]
		count: u64(count)
		kind:  .q8_0
		size:  u64(count / quant_block_size * q8_block_bytes)
	}
	g := Gguf{
		tensors: {
			'first':  matrix
			'second': matrix
		}
	}
	g.check_weight_budget(ModelOptions{})!
	g.check_weight_budget(backend: .vulkan)!
}

fn test_vulkan_weight_budget_counts_packed_bytes_and_f16_expansion() ! {
	count := f32_weight_byte_limit / 4
	dense := TensorInfo{ shape: [32, count / 32], count: u64(count), kind: .fp16, size: u64(count * 2) }
	rows := f32_weight_byte_limit / (2 * q8_block_bytes)
	packed := TensorInfo{ shape: [32, rows, 2], count: u64(64 * rows), kind: .q8_0, size: u64(2 * q8_block_bytes * rows) }
	mut tensors := {
		'dense': dense
	}
	for i in 0 .. 16 {
		tensors['packed.${i}'] = packed
	}
	g := Gguf{ tensors: tensors }
	g.check_weight_budget(ModelOptions{})!
	mut rejected := false
	g.check_weight_budget(backend: .vulkan) or {
		assert err.msg().contains('GPU weight data exceeds')
		rejected = true
	}
	assert rejected
}
