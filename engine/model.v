module engine

import math
import simd
import sync
import vsl.float.float32

enum RopeLayout {
	interleaved
	split_half
}

const grouped_attention_architectures = ['apertus', 'arcee', 'chatglm', 'ernie4_5', 'exaone', 'glm4',
	'internlm2', 'maincoder', 'plamo', 'qwen', 'seed_oss', 'smollm3', 'xverse']
const classic_decoder_architectures = ['baichuan', 'bloom', 'codeshell', 'gptneox', 'olmo', 'orion',
	'phi2', 'starcoder', 'starcoder2']

enum ParallelFfn {
	none
	attention_input
	layer_input
}

struct Config {
	dim                int
	hidden             int
	heads              int
	kv_heads           int
	head_size          int
	q_size             int
	kv_size            int
	layers             int
	context            int
	pooling            u32
	epsilon            f32
	rope_base          f32
	rope_factor        f32 = 1
	rope_width         int
	rope_layout        RopeLayout
	qk_norm_after_rope bool
	fused_ffn          bool
	parallel_ffn       ParallelFfn
	rope_skip_interval int
	alibi_slopes       []f32
	qkv_clamp          f32
	prescale_query     bool
	bitnet             bool
	phi3               bool
	phi3_rope          Phi3Rope
	qwen3vl            Qwen3VLConfig
	shared_hidden      int
	expert_count       int
	experts_used       int
	expert_scale       f32
	delta              DeltaConfig
	short_conv         ShortConvConfig
	gemma              GemmaConfig
	gemma4             Gemma4Config

	bidirectional    bool
	embedding_gemma2 GemmaEmbedding2Config
}

fn (c Config) rope_frequencies() []f64 {
	mut frequencies := []f64{len: c.rope_width / 2}
	for i in 0 .. frequencies.len {
		frequencies[i] = math.pow(c.rope_base, -2.0 * f64(i) / c.rope_width)
	}
	return frequencies
}

struct AttentionWeights {
	wq       &WeightMatrix = unsafe { nil }
	wk       &WeightMatrix = unsafe { nil }
	wv       &WeightMatrix = unsafe { nil }
	wqkv     &WeightMatrix = unsafe { nil }
	qkv_bias []f32
	q_bias   []f32
	k_bias   []f32
	v_bias   []f32
	q_norm   []f32
	k_norm   []f32
	sub_norm []f32
	wo       &WeightMatrix = unsafe { nil }
	o_bias   []f32
}

struct Layer {
	attn_norm       []f32
	attn_norm_bias  []f32
	post_attn_norm  []f32
	window          int
	attention       AttentionWeights
	delta           &DeltaLayer     = unsafe { nil }
	short_conv      &ShortConvLayer = unsafe { nil }
	ffn_norm        []f32
	ffn_norm_bias   []f32
	post_ffn_norm   []f32
	ffn             FeedForward
	input_embedding PerLayerEmbedding
	output_scale    ?f32
}

@[heap; noinit]
pub struct Model {
	arch                string
	config              Config
	tokenizer           Tokenizer
	embedding           &WeightMatrix = unsafe { nil }
	position_embedding  &WeightMatrix = unsafe { nil }
	embedding_norm      []f32
	embedding_norm_bias []f32
	norm                []f32
	norm_bias           []f32
	classifier          &WeightMatrix = unsafe { nil }
	classifier_bias     []f32
	embedding_head      EmbeddingHead
	gemma2_encoder      GemmaEmbedding2Weights
	gemma4_inputs       Gemma4InputWeights
	gemma4_rope_factors []f32
	layers              []Layer
	rope_freq           []f64
	options             ModelOptions
	shapes              map[string][]int
mut:
	offload       &OffloadLayout  = unsafe { nil }
	pool          &ProjectionPool = unsafe { nil }
	mappings      []ModelMapping
	lora_budget   ModelOptions
	lora_adapters []&LoraAdapter
	state_digest  []u8
	model_name    string
	chat_template string
	file_type     u32
	has_file_type bool
	param_count   u64
	file_size     u64
	dominant_kind WeightKind
	lifecycle     &sync.Mutex = sync.new_mutex()
	live_contexts int
	closed        bool
}

fn read_config(g &Gguf, architecture string) !Config {
	if architecture == 'gemma4' {
		return read_gemma4_config(g)
	}
	dim := g.value[u32]('${architecture}.embedding_length')!
	ffn_length := if architecture == 'qwen35moe' {
		g.value[u32]('qwen35moe.expert_feed_forward_length')!
	} else {
		g.value[u32]('${architecture}.feed_forward_length')!
	}
	shared_hidden := if architecture == 'qwen35moe' {
		g.value[u32]('qwen35moe.expert_shared_feed_forward_length')!
	} else {
		u32(0)
	}
	if architecture == 'qwen35moe' && (shared_hidden == 0 || shared_hidden > 32768) {
		return error('invalid Qwen3.5 shared expert width')
	}
	layers := g.value[u32]('${architecture}.block_count')!
	if dim == 0 || dim > 8192 || layers == 0 || layers > 128 {
		return error('invalid or unsupported ${architecture} model dimensions')
	}
	is_gemma_embedding2 := architecture == 'gemma-embedding2'
	encoder := if is_gemma_embedding2 {
		read_gemma_embedding2_config(g, int(dim), int(layers))!
	} else {
		GemmaEmbedding2Config{}
	}
	heads := if is_gemma_embedding2 {
		u32(encoder.layers[0].heads)
	} else {
		g.value[u32]('${architecture}.attention.head_count')!
	}
	short_conv, kv_heads := if architecture == 'lfm2' {
		read_short_conv_config(g, layers)!
	} else if is_gemma_embedding2 {
		ShortConvConfig{}, u32(encoder.layers[0].kv_heads)
	} else {
		ShortConvConfig{}, g.optional[u32]('${architecture}.attention.head_count_kv', heads)!
	}
	context := g.value[u32]('${architecture}.context_length')!
	is_gpt2 := architecture == 'gpt2'
	uses_layer_norm := is_gpt2 || (architecture in classic_decoder_architectures
		&& architecture != 'baichuan')
	epsilon_suffix := if uses_layer_norm { 'layer_norm_epsilon' } else { 'layer_norm_rms_epsilon' }
	epsilon := g.value[f32]('${architecture}.attention.${epsilon_suffix}')!
	rope_base := g.optional[f32]('${architecture}.rope.freq_base', 10000)!
	if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || context == 0
		|| context > 262144 || epsilon <= 0 || math.is_nan(epsilon) || math.is_inf(epsilon, 0)
		|| rope_base <= 0 || math.is_nan(rope_base) || math.is_inf(rope_base, 0) {
		return error('invalid or unsupported ${architecture} model parameters')
	}
	is_qwen3_moe := architecture == 'qwen3moe'
	is_qwen35 := architecture in ['qwen35', 'qwen35moe']
	is_gemma3 := architecture == 'gemma3'
	is_gemma2 := architecture == 'gemma2'
	is_gemma_embedding := architecture == 'gemma-embedding' || is_gemma_embedding2
	is_gemma := architecture == 'gemma' || is_gemma2 || is_gemma3 || is_gemma_embedding
	is_bitnet := architecture == 'bitnet'
	is_phi3 := architecture == 'phi3'
	head_size := if is_gemma_embedding2 {
		u32(encoder.layers[0].head_size)
	} else {
		g.optional[u32]('${architecture}.attention.key_length', dim / heads)!
	}
	rope_width := if is_gemma_embedding2 {
		u32(encoder.layers[0].rope_width)
	} else {
		g.optional[u32]('${architecture}.rope.dimension_count', head_size)!
	}
	q_size := u64(head_size) * heads
	no_rope := architecture in ['bloom', 'gpt2', 'starcoder']
		|| (architecture == 'baichuan' && layers != 32)
	// The pinned Phi-3 graph uses full attention even with a sliding-window hint.
	sliding := if is_gemma_embedding {
		g.value[u32]('${architecture}.attention.sliding_window')!
	} else {
		g.optional[u32]('${architecture}.attention.sliding_window', if is_gemma2 { 4096 } else { 0 })!
	}
	rope_scaling := g.optional[string]('${architecture}.rope.scaling.type', if is_gemma3 {
		'linear'
	} else {
		'none'
	})!
	legacy_factor := g.optional[f32]('${architecture}.rope.scale_linear', 1)!
	rope_factor := g.optional[f32]('${architecture}.rope.scaling.factor', legacy_factor)!
	if head_size == 0 || head_size % 2 != 0 || q_size > u64(f32_weight_byte_limit / 4) / dim
		|| (architecture in ['llama', 'qwen2', 'lfm2', 'gpt2', 'phi3', 'bitnet'] && q_size != dim)
		|| (!no_rope && (rope_width == 0 || rope_width > head_size || rope_width % 2 != 0))
		|| (!no_rope && !is_qwen35 && !is_gemma_embedding2
			&& architecture !in ['chatglm', 'glm4', 'gptneox', 'phi2'] && rope_width != head_size)
		|| (!is_gemma_embedding2 && g.optional[u32]('${architecture}.attention.value_length', dim / heads)! != head_size)
		|| (!is_gemma && !is_phi3 && !is_bitnet && (rope_scaling != 'none' || rope_factor != 1
			|| (sliding != 0 && architecture != 'starcoder2')))
		|| (is_gemma && rope_scaling !in ['none', 'linear'])
		|| (is_bitnet && (rope_scaling !in ['none', 'linear'] || sliding != 0))
		|| (is_phi3 && rope_scaling !in ['none', 'linear', 'longrope'])
		|| rope_factor <= 0 || math.is_inf(rope_factor, 0) || math.is_nan(rope_factor) {
		return error('unsupported ${architecture} attention dimensions or RoPE scaling')
	}
	qkv_clamp := if architecture == 'olmo' {
		g.optional[f32]('olmo.attention.clamp_kqv', 0)!
	} else {
		f32(0)
	}
	if qkv_clamp < 0 || math.is_nan(qkv_clamp) || math.is_inf(qkv_clamp, 0) {
		return error('invalid attention clamp')
	}
	parallel_ffn := if architecture in ['phi2', 'plamo'] {
		ParallelFfn.attention_input
	} else if architecture == 'gptneox' && g.value[bool]('gptneox.use_parallel_residual')! {
		ParallelFfn.layer_input
	} else {
		ParallelFfn.none
	}
	expert_count := g.optional[u32]('${architecture}.expert_count', 0)!
	experts_used := g.optional[u32]('${architecture}.expert_used_count', 0)!
	if expert_count > 256 || experts_used > expert_count
		|| ((expert_count > 0 || is_qwen3_moe || architecture == 'qwen35moe') && experts_used == 0) {
		return error('invalid MoE expert counts')
	}
	mut hidden := ffn_length
	if architecture == 'qwen' {
		if hidden % 2 != 0 {
			return error('invalid Qwen feed-forward width')
		}
		hidden /= 2
	}
	if is_qwen3_moe {
		expert_length := g.optional[u32]('qwen3moe.expert_feed_forward_length', 0)!
		hidden = if expert_length > 0 { expert_length } else { ffn_length / experts_used }
	}
	if hidden == 0 || hidden > 32768 {
		return error('invalid or unsupported ${architecture} feed-forward width')
	}
	qwen3vl := if architecture == 'qwen3vl' {
		read_qwen3vl_config(g, rope_width, layers)!
	} else {
		Qwen3VLConfig{}
	}
	mut expert_scale := f32(1)
	if expert_count > 0 {
		if architecture !in ['llama', 'qwen3moe', 'qwen35moe']
			|| g.optional[u32]('${architecture}.expert_group_count', 0)! > 1
			|| g.optional[u32]('${architecture}.expert_shared_count', 0)! != 0 {
			return error('MoE requires Llama, Qwen3 MoE or Qwen3.5 MoE layers with ungrouped, routed experts')
		}
		scale := g.optional[f32]('${architecture}.expert_weights_scale', 1)!
		if scale < 0 || math.is_nan(scale) || math.is_inf(scale, 0) {
			return error('invalid MoE expert weights scale')
		}
		if scale != 0 {
			expert_scale = scale
		}
	}
	config := Config{
		dim:                int(dim)
		hidden:             int(hidden)
		heads:              int(heads)
		kv_heads:           int(kv_heads)
		head_size:          int(head_size)
		q_size:             int(q_size)
		kv_size:            int(u64(head_size) * kv_heads)
		layers:             int(layers)
		context:            int(context)
		pooling:            g.optional[u32]('${architecture}.pooling_type', 0)!
		epsilon:            epsilon
		rope_base:          rope_base
		rope_factor:        if rope_scaling == 'none' { f32(1) } else { rope_factor }
		rope_width:         if no_rope { 0 } else { int(rope_width) }
		rope_layout:        if architecture in ['llama', 'arcee', 'baichuan', 'chatglm', 'ernie4_5',
			'glm4', 'internlm2', 'maincoder', 'olmo', 'smollm3', 'xverse'] {
			.interleaved
		} else {
			.split_half
		}
		qk_norm_after_rope: architecture == 'maincoder'
		fused_ffn:          architecture in ['chatglm', 'glm4']
		parallel_ffn:       parallel_ffn
		rope_skip_interval: if architecture == 'smollm3' { 4 } else { 0 }
		alibi_slopes:       if architecture == 'bloom' || (architecture == 'baichuan' && layers == 40) {
			alibi_slopes(int(heads), 8)
		} else {
			[]f32{}
		}
		qkv_clamp:          qkv_clamp
		prescale_query:     architecture == 'phi2'
		bitnet:             is_bitnet
		phi3:               is_phi3
		phi3_rope:          if is_phi3 {
			read_phi3_rope(g, rope_width, context)!
		} else {
			Phi3Rope{}
		}
		qwen3vl:            qwen3vl
		shared_hidden:      int(shared_hidden)
		expert_count:       int(expert_count)
		experts_used:       int(experts_used)
		expert_scale:       expert_scale
		delta:              if is_qwen35 {
			read_delta_config(g, architecture)!
		} else {
			DeltaConfig{}
		}
		short_conv:         short_conv

		bidirectional:    is_gemma_embedding
		embedding_gemma2: encoder
	}
	return if is_gemma {
		Config{ ...config, gemma: read_gemma_config(g, architecture, config, sliding)! }
	} else {
		config
	}
}

fn load_model(source &Gguf, options ModelOptions) !Model {
	architecture := source.value[string]('general.architecture')!
	new_decoder := architecture in grouped_attention_architectures
		|| architecture in classic_decoder_architectures
	if architecture !in ['llama', 'qwen2', 'qwen3', 'qwen3moe', 'qwen35', 'qwen35moe', 'qwen3vl',
		'lfm2', 'gpt2', 'gemma', 'gemma2', 'gemma3', 'gemma4', 'gemma-embedding', 'gemma-embedding2',
		'phi3', 'bitnet']
		&& !new_decoder {
		return error('unsupported model architecture: ${architecture}')
	}
	// Layer placement charges only selected projections to the device. Auxiliary
	// models and adapters stay on the host and share the existing host budgets.
	budget_options := if options.n_gpu_layers != none {
		ModelOptions{ ...options, backend: .cpu }
	} else {
		options
	}
	lora_budget := source.check_weight_budget(budget_options)!
	mut layout := source.with_weight_scales()!
	c := read_config(&layout, architecture)!
	options.validate_kv_types()!
	if c.bidirectional && options.host_kv_type != .fp32 {
		return error('compact host KV requires a causal decoder')
	}
	if requested := options.n_gpu_layers {
		layout.offload = new_offload_layout(source, c.layers, requested, options)!
		layout.offload.configure_attention(c, options.gpu_attention)!
		layout.offload.start(requested, true)!
	} else if options.gpu_experts != none || options.gpu_attention || options.dynamic_experts {
		return error('--gpu-experts and --gpu-attention require --n-gpu-layers')
	} else if options.cpu_moe {
		return error('--cpu-moe requires --n-gpu-layers')
	}
	mut model := load_model_weights(&layout, architecture, new_decoder, c, options, lora_budget) or {
		if !isnil(layout.offload) {
			layout.offload.close_pending()
		}
		return err
	}
	model.offload = layout.offload
	model.model_name = source.optional[string]('general.name', architecture) or { architecture }
	model.chat_template = source.optional[string]('tokenizer.chat_template', '') or { '' }
	if ft := source.value[u32]('general.file_type') {
		model.file_type = ft
		model.has_file_type = true
	}
	mut params := u64(0)
	mut best_kind := WeightKind.fp32
	mut best_count := u64(0)
	for _, info in source.tensors {
		params += info.count
		if info.count > best_count {
			best_count = info.count
			best_kind = info.kind
		}
	}
	model.param_count = params
	model.dominant_kind = best_kind
	return model
}

fn load_model_weights(g &Gguf, architecture string, new_decoder bool, c Config, options ModelOptions, lora_budget ModelOptions) !Model {
	tokenizer := new_tokenizer(g)!
	if architecture == 'gemma4' {
		return load_gemma4_model(g, c, tokenizer, options, lora_budget)
	}
	vocab_size := tokenizer.tokens.len
	has_embedding := architecture != 'codeshell' || 'token_embd.weight' in g.tensors
	embedding := if has_embedding {
		g.matrix('token_embd.weight', vocab_size, c.dim)!
	} else {
		g.matrix('output.weight', vocab_size, c.dim)!
	}
	is_gpt2 := architecture == 'gpt2'
	position_table := is_gpt2 || architecture == 'starcoder'
	position_embedding := if position_table {
		g.matrix('position_embd.weight', c.context, c.dim)!
	} else {
		&WeightMatrix(unsafe { nil })
	}
	norm_name := if architecture == 'lfm2' {
		'token_embd_norm.weight'
	} else {
		'output_norm.weight'
	}
	has_affine_norm := is_gpt2 || architecture in ['bloom', 'codeshell', 'gptneox', 'orion', 'phi2',
		'starcoder', 'starcoder2']
	norm := if architecture == 'olmo' { []f32{} } else { g.vector(norm_name, c.dim)! }
	norm_bias := if has_affine_norm { g.vector('output_norm.bias', c.dim)! } else { []f32{} }
	tied_gemma := architecture in ['gemma', 'gemma2']
	is_gemma_embedding2 := c.embedding_gemma2.layer_width > 0
	has_output := !c.bitnet && !tied_gemma && !is_gemma_embedding2 && 'output.weight' in g.tensors
	if architecture in ['apertus', 'baichuan', 'codeshell', 'gptneox', 'internlm2', 'orion', 'phi2',
		'plamo', 'qwen', 'xverse'] && !has_output {
		return error('missing tensor output.weight')
	}
	has_output_bias := architecture == 'phi2' || (is_gpt2 && 'output.bias' in g.tensors)
	classifier_bias := if has_output_bias { g.vector('output.bias', vocab_size)! } else { []f32{} }
	classifier := if has_output {
		g.matrix('output.weight', vocab_size, c.dim)!
	} else {
		embedding
	}
	embedding_head := if architecture == 'gemma-embedding' {
		load_gemma_embedding_head(g, c.dim)!
	} else {
		EmbeddingHead{}
	}
	encoder2_weights := if is_gemma_embedding2 {
		load_gemma_embedding2_weights(g, c)!
	} else {
		GemmaEmbedding2Weights{}
	}
	is_qwen35 := architecture in ['qwen35', 'qwen35moe']
	has_post_norm := architecture in ['gemma2', 'gemma3', 'glm4'] || c.bidirectional
	ffn_norm_name := if is_qwen35 || architecture == 'seed_oss' {
		'post_attention_norm.weight'
	} else {
		'ffn_norm.weight'
	}
	has_attention_bias := architecture == 'qwen2'
	has_fused_attention := architecture in ['bloom', 'gptneox', 'qwen', 'starcoder']
	has_qk_norm := architecture in ['qwen3', 'qwen3moe', 'qwen35', 'qwen35moe', 'qwen3vl', 'lfm2',
		'gemma3', 'apertus', 'maincoder'] || c.bidirectional
	dense_attention_count := 4 + 3 * int(has_attention_bias) + 2 * int(has_qk_norm)
	ungated_ffn := architecture in ['apertus', 'arcee']
	gelu_ffn := has_affine_norm && architecture != 'orion'
	ffn_tensor_count := if c.phi3 || c.fused_ffn || ungated_ffn || gelu_ffn {
		2
	} else {
		3 + int(c.expert_count > 0) + 4 * int(c.shared_hidden > 0)
	}
	mut expected_count := int(has_embedding) + int(norm.len > 0) + int(has_output)
	expected_count += int(position_table) + int(has_affine_norm) + int(has_output_bias)
	expected_count += 2 * int(architecture == 'bloom')
	expected_count += int(!isnil(embedding_head.first)) + int(!isnil(embedding_head.second))
	expected_count += 3 * int(is_gemma_embedding2)
	expected_count += int(c.phi3_rope.short_factors.len > 0) + int(c.phi3_rope.long_factors.len > 0)
	mut rope_freq := c.rope_frequencies()
	if architecture in ['llama', 'apertus', 'arcee', 'exaone'] && 'rope_freqs.weight' in g.tensors {
		factors := g.vector('rope_freqs.weight', rope_freq.len)!
		for i, factor in factors {
			if factor <= 0 || math.is_nan(factor) || math.is_inf(factor, 0) {
				return error('invalid RoPE frequency factor at index ${i}')
			}
			rope_freq[i] /= f64(factor)
		}
		expected_count++
	}
	xielu := if architecture == 'apertus' {
		read_xielu_layers(g, c.layers)!
	} else {
		[]XieluParameters{}
	}
	mut layers := []Layer{cap: c.layers}
	for i in 0 .. c.layers {
		prefix := 'blk.${i}.'
		shape := c.encoder_attention(i)
		recurrent := c.delta.recurrent(i)
		convolution := c.short_conv.recurrent(i)
		gemma_qkv := tied_gemma || architecture == 'gemma-embedding'
		fused_attention := is_gpt2 || has_fused_attention
			|| ((c.phi3 || gemma_qkv || new_decoder) && prefix + 'attn_qkv.weight' in g.tensors)
		attention_count := if recurrent {
			9
		} else if convolution {
			3
		} else if fused_attention {
			2 + 2 * int(has_qk_norm)
		} else {
			dense_attention_count
		}
		expected_count += if is_gpt2 {
			12
		} else {
			norm_count := if architecture == 'olmo' {
				0
			} else if c.parallel_ffn == .attention_input {
				1
			} else {
				2
			}
			attention_count + norm_count * (1 + int(has_affine_norm)) + ffn_tensor_count
		}
		expected_count += 2 * int(has_post_norm || c.bitnet)
		expected_count += 4 * int(is_gemma_embedding2)
		mut attention_weights := if recurrent || convolution {
			AttentionWeights{}
		} else if fused_attention {
			load_fused_attention(g, prefix, shape, is_gpt2, has_qk_norm)!
		} else {
			load_attention(g, prefix, shape, has_attention_bias, has_qk_norm)!
		}
		if gemma_qkv || new_decoder {
			biases := qkv_biases(g, prefix, shape, fused_attention)!
			if has_fused_attention && biases.qkv.len == 0 {
				return error('missing tensor ${prefix}attn_qkv.bias')
			}
			expected_count += int(biases.qkv.len > 0) + int(biases.q.len > 0) +
				int(biases.k.len > 0) + int(biases.v.len > 0)
			output_bias := if architecture in ['bloom', 'codeshell', 'gptneox', 'phi2', 'starcoder',
				'starcoder2'] {
				g.vector(prefix + 'attn_output.bias', c.dim)!
			} else if architecture == 'apertus' {
				optional_vector(g, prefix + 'attn_output.bias', c.dim)!
			} else {
				[]f32{}
			}
			expected_count += int(output_bias.len > 0)
			if architecture == 'apertus' {
				// The pinned graph uses RMS weights and does not apply stored Q/K biases.
				expected_count += int(optional_vector(g, prefix + 'attn_q_norm.bias',
					c.head_size)!.len > 0)
				expected_count += int(optional_vector(g, prefix + 'attn_k_norm.bias',
					c.head_size)!.len > 0)
			}
			attention_weights = AttentionWeights{
				...attention_weights
				qkv_bias: biases.qkv
				q_bias:   biases.q
				k_bias:   biases.k
				v_bias:   biases.v
				o_bias:   output_bias
			}
		}
		ffn := if is_gpt2 {
			load_gpt2_feed_forward(g, prefix, c)!
		} else if gelu_ffn {
			weights := load_gelu_feed_forward(g, prefix, c)!
			expected_count += int(weights.up_bias.len > 0) + int(weights.down_bias.len > 0)
			FeedForward(weights)
		} else if ungated_ffn {
			load_ungated_feed_forward(g, prefix, c, if xielu.len > 0 {
				?XieluParameters(xielu[i])
			} else {
				none
			})!
		} else {
			load_feed_forward(g, prefix, c)!
		}
		layers << Layer{
			attn_norm:       if architecture == 'olmo' {
				[]f32{}
			} else {
				g.vector(prefix + 'attn_norm.weight', c.dim)!
			}
			attn_norm_bias:  if has_affine_norm {
				g.vector(prefix + 'attn_norm.bias', c.dim)!
			} else {
				[]f32{}
			}
			post_attn_norm:  if has_post_norm {
				g.vector(prefix + 'post_attention_norm.weight', c.dim)!
			} else {
				[]f32{}
			}
			window:          c.gemma.window_at(i)
			attention:       attention_weights
			delta:           if recurrent {
				load_delta_layer(g, prefix, c.dim, c.delta)!
			} else {
				unsafe { nil }
			}
			short_conv:      if convolution {
				load_short_conv(g, prefix, c.dim, c.short_conv.kernel)!
			} else {
				unsafe { nil }
			}
			ffn_norm:        if c.parallel_ffn == .attention_input || architecture == 'olmo' {
				[]f32{}
			} else {
				g.vector(prefix + ffn_norm_name, c.dim)!
			}
			ffn_norm_bias:   if has_affine_norm && c.parallel_ffn != .attention_input {
				g.vector(prefix + 'ffn_norm.bias', c.dim)!
			} else {
				[]f32{}
			}
			post_ffn_norm:   if has_post_norm {
				g.vector(prefix + 'post_ffw_norm.weight', c.dim)!
			} else {
				[]f32{}
			}
			ffn:             ffn
			input_embedding: if is_gemma_embedding2 {
				load_per_layer_embedding(g, prefix, c)!
			} else {
				PerLayerEmbedding{}
			}
		}
	}
	if g.tensors.len != expected_count {
		return error('model contains tensors outside the supported ${architecture} layout')
	}
	mut shapes := map[string][]int{}
	for name, tensor in g.tensors {
		shapes[name] = tensor.shape
	}
	return Model{
		arch:                architecture
		config:              c
		tokenizer:           tokenizer
		embedding:           embedding
		position_embedding:  position_embedding
		embedding_norm:      if architecture == 'bloom' {
			g.vector('token_embd_norm.weight', c.dim)!
		} else {
			[]f32{}
		}
		embedding_norm_bias: if architecture == 'bloom' {
			g.vector('token_embd_norm.bias', c.dim)!
		} else {
			[]f32{}
		}
		norm:                norm
		norm_bias:           norm_bias
		classifier:          classifier
		classifier_bias:     classifier_bias
		embedding_head:      embedding_head
		gemma2_encoder:      encoder2_weights
		layers:              layers
		rope_freq:           rope_freq
		options:             options
		shapes:              shapes
		lora_budget:         lora_budget
	}
}

fn load_attention(g &Gguf, prefix string, c Config, has_bias bool, has_qk_norm bool) !AttentionWeights {
	query_rows := if c.delta.interval > 0 { 2 * c.q_size } else { c.q_size }
	return AttentionWeights{
		wq:       g.matrix(prefix + 'attn_q.weight', query_rows, c.dim)!
		wk:       g.matrix(prefix + 'attn_k.weight', c.kv_size, c.dim)!
		wv:       g.matrix(prefix + 'attn_v.weight', c.kv_size, c.dim)!
		wo:       g.matrix(prefix + 'attn_output.weight', c.dim, c.q_size)!
		q_bias:   if has_bias { g.vector(prefix + 'attn_q.bias', c.q_size)! } else { []f32{} }
		k_bias:   if has_bias { g.vector(prefix + 'attn_k.bias', c.kv_size)! } else { []f32{} }
		v_bias:   if has_bias { g.vector(prefix + 'attn_v.bias', c.kv_size)! } else { []f32{} }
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
		sub_norm: if c.bitnet {
			g.vector(prefix + 'attn_sub_norm.weight', c.q_size)!
		} else {
			[]f32{}
		}
	}
}

struct LayerState {
mut:
	history []f32
	memory  []f32
}

struct KvCache {
	kv_type GpuKvType
	// Logical F32 layer bases map to the corresponding packed word offsets.
	packed_offsets map[int]int
mut:
	packed        []u32
	keys          []f32
	values        []f32
	recurrent     []LayerState
	cells         []CacheCell
	next_position int
	shift_pending bool
	shared        &SharedKvCache = unsafe { nil }
	shared_rows   []int
	rollback      RecurrentRollback
}

const cache_byte_limit = u64(128) * 1024 * 1024

fn (c Config) cache_elements() (i64, i64) {
	if c.gemma4.layers.len > 0 {
		return i64(c.gemma4.cache_width), 0
	}
	if c.delta.interval > 0 {
		attention_layers := c.layers / c.delta.interval
		recurrent_elements := i64(c.layers - attention_layers) * (c.delta.history_size() + c.delta.memory_size())
		return i64(attention_layers) * c.kv_size, recurrent_elements
	}
	return i64(c.layers - c.short_conv.count) * c.kv_size, i64(c.short_conv.count) * c.dim * (c.short_conv.kernel - 1)
}

fn (c Config) cache_layer_width(layer int) int {
	if c.gemma4.layers.len > 0 {
		shape := c.gemma4.layers[layer]
		return if shape.cache_source == layer {
			shape.attention.head_size * shape.attention.kv_heads
		} else {
			0
		}
	}
	return if c.delta.recurrent(layer) || c.short_conv.recurrent(layer) { 0 } else { c.kv_size }
}

fn (c Config) max_cache_positions(max_bytes u64, kind GpuKvType) i64 {
	per_position, recurrent := c.cache_elements()
	element_limit := i64(max_bytes / sizeof(f32))
	if recurrent > element_limit {
		return 0
	}
	if per_position == 0 { return i64(c.context) }
	words := c.host_kv_words(kind)
	// Even for packed storage the layer offsets use logical F32 indices.
	stride := if kind == .fp32 { per_position } else { math.max(per_position, words) }
	return math.min(i64(c.context), math.min(i64(max_int) / stride,
		(element_limit - recurrent) / words))
}

@[params]
struct CacheOptions {
	kv_type        GpuKvType
	rollback_slots int
}

fn new_cache(c Config, positions int, max_bytes u64, options CacheOptions) !KvCache {
	if options.rollback_slots < 0 {
		return error('recurrent rollback slots cannot be negative')
	}
	slots := math.min(options.rollback_slots, positions - 1)
	base, stride := c.rollback_elements(slots)
	steps := stride * slots
	extra_bytes := u64(base + steps) * sizeof(f32)
	if base > max_int || steps > max_int || extra_bytes > max_bytes
		|| i64(positions) > c.max_cache_positions(max_bytes - extra_bytes, options.kv_type) {
		return error('inference cache exceeds the model cache capacity with a ${max_bytes}-byte budget; choose a smaller --ctx-size')
	}
	per_position, _ := c.cache_elements()
	elements := if options.kv_type == .fp32 { int(per_position * positions) } else { 0 }
	mut offsets := map[int]int{}
	mut packed_words := 0
	if options.kv_type != .fp32 {
		mut layer_base := 0
		for i in 0 .. c.layers {
			width := c.cache_layer_width(i)
			if width == 0 { continue }
			offsets[layer_base] = packed_words
			packed_words += positions * c.layer_kv_words(i, options.kv_type)
			layer_base += positions * width
		}
	}
	mut recurrent := []LayerState{len: c.layers}
	for index in 0 .. c.layers {
		if c.delta.recurrent(index) {
			recurrent[index] = LayerState{
				history: []f32{len: c.delta.history_size()}
				memory:  []f32{len: c.delta.memory_size()}
			}
		} else if c.short_conv.recurrent(index) {
			recurrent[index] = LayerState{
				history: []f32{len: c.dim * (c.short_conv.kernel - 1)}
			}
		}
	}
	return KvCache{
		kv_type:        options.kv_type
		packed_offsets: offsets
		packed:         []u32{len: packed_words}
		keys:           []f32{len: elements}
		values:         []f32{len: elements}
		recurrent:      recurrent
		rollback:       RecurrentRollback{
			slots:  if stride > 0 { slots } else { 0 }
			stride: int(stride)
			base:   []f32{len: int(base)}
			steps:  []f32{len: int(steps)}
		}
	}
}

@[direct_array_access]
fn rms_scale(x []f32, epsilon f32) f32 {
	xp := unsafe { &f32(x.data) }
	mut acc := simd.splat_f32x8(0)
	mut i := 0
	for ; i + 8 <= x.len; i += 8 {
		v := load_f32x8_ptr(unsafe { xp + i })
		acc = acc + v * v
	}
	lanes := acc.to_array()
	mut squares := f64(lanes[0]) + f64(lanes[1]) + f64(lanes[2]) + f64(lanes[3]) + f64(lanes[4]) +
		f64(lanes[5]) + f64(lanes[6]) + f64(lanes[7])
	for ; i < x.len; i++ {
		v := x[i]
		squares += f64(v) * f64(v)
	}
	return f32(1.0 / math.sqrt(squares / x.len + epsilon))
}

// GGML accumulates F32 products in F64 and rounds the mean before sqrt.
@[direct_array_access; noalloc]
fn ggml_rms_scale(x []f32, epsilon f32) f32 {
	mut squares := f64(0)
	for value in x {
		squares += f64(value * value)
	}
	mean := f32(squares / x.len)
	return 1.0 / f32(math.sqrt(mean + epsilon))
}

@[params]
struct RmsNormOptions {
	round_variance bool
}

fn (options RmsNormOptions) scale(x []f32, epsilon f32) f32 {
	return if options.round_variance { ggml_rms_scale(x, epsilon) } else { rms_scale(x, epsilon) }
}

@[direct_array_access]
fn rms_norm_into(x []f32, weight []f32, epsilon f32, options RmsNormOptions, mut out []f32) {
	scale := options.scale(x, epsilon)
	scale_v := simd.splat_f32x8(scale)
	xp := unsafe { &f32(x.data) }
	wp := unsafe { &f32(weight.data) }
	op := unsafe { &f32(out.data) }
	mut i := 0
	for ; i + 8 <= x.len; i += 8 {
		unsafe {
			xv := load_f32x8_ptr(xp + i)
			wv := load_f32x8_ptr(wp + i)
			store_f32x8_ptr(op + i, xv * scale_v * wv)
		}
	}
	for ; i < x.len; i++ {
		out[i] = x[i] * scale * weight[i]
	}
}

@[direct_array_access]
fn rms_norm(x []f32, weight []f32, epsilon f32, options RmsNormOptions) []f32 {
	mut out := []f32{len: x.len}
	rms_norm_into(x, weight, epsilon, options, mut out)
	return out
}

@[direct_array_access]
fn rms_norm_heads(mut x []f32, weight []f32, epsilon f32, options RmsNormOptions) {
	xp := unsafe { &f32(x.data) }
	wp := unsafe { &f32(weight.data) }
	wlen := weight.len
	for start := 0; start < x.len; start += wlen {
		scale := options.scale(unsafe { x[start..start + wlen] }, epsilon)
		scale_v := simd.splat_f32x8(scale)
		mut i := 0
		for ; i + 8 <= wlen; i += 8 {
			unsafe {
				xv := load_f32x8_ptr(xp + start + i)
				wv := load_f32x8_ptr(wp + i)
				store_f32x8_ptr(xp + start + i, xv * scale_v * wv)
			}
		}
		for ; i < wlen; i++ {
			x[start + i] = x[start + i] * scale * weight[i]
		}
	}
}

@[direct_array_access]
fn rotate(mut x []f32, head_size int, layout RopeLayout, cosine []f32, sine []f32) {
	if cosine.len == 0 {
		return
	}
	stride, pair_offset := if layout == .split_half { 1, cosine.len } else { 2, 1 }
	for start := 0; start < x.len; start += head_size {
		for pair in 0 .. cosine.len {
			i := start + pair * stride
			j := i + pair_offset
			first, second := x[i], x[j]
			c_val := cosine[pair]
			s_val := sine[pair]
			x[i] = first * c_val - second * s_val
			x[j] = first * s_val + second * c_val
		}
	}
}

@[direct_array_access]
fn softmax(mut values []f32) {
	simd_softmax_in_place(mut values, values.len)
}

@[params]
struct AttentionMask {
	cells          []CacheCell
	rows           []int
	first_position int
	query_position int
}

fn alibi_slopes(heads int, maximum_bias f32) []f32 {
	mut power := 1
	for power * 2 <= heads {
		power *= 2
	}
	base := math.powf(2, -maximum_bias / f32(power))
	extra_base := math.powf(2, -maximum_bias / (2 * f32(power)))
	return []f32{len: heads, init: if index < power {
		math.powf(base, f32(index + 1))
	} else {
		math.powf(extra_base, f32(2 * (index - power) + 1))
	}}
}

@[direct_array_access]
fn attention(query []f32, keys []f32, values []f32, c Config, position int, mask AttentionMask) []f32 {
	mut result := []f32{len: c.q_size}
	mut scores := []f32{len: position + 1}
	attention_into(query, keys, values, c, position, mask, mut result, mut scores)
	return result
}

@[direct_array_access]
fn attention_into(query []f32, keys []f32, values []f32, c Config, position int, mask AttentionMask, mut result []f32, mut scores []f32) {
	n_pos := position + 1
	scale := causal_attention_scale(c)
	group_size := c.heads / c.kv_heads
	head_size := c.head_size
	kv_size := c.kv_size
	attention_cap := c.gemma.attention_cap
	qp := unsafe { &f32(query.data) }
	kp := unsafe { &f32(keys.data) }
	vp := unsafe { &f32(values.data) }
	rp := unsafe { &f32(result.data) }
	sp := unsafe { &f32(scores.data) }

	if mask.rows.len == 0 && mask.cells.len == 0 && attention_cap == 0 && c.alibi_slopes.len == 0 {
		if head_size == 8 {
			for head in 0 .. c.heads {
				q_start := head * 8
				kv_head := (head / group_size) * 8
				qv := load_f32x8_ptr(unsafe { qp + q_start })
				mut k_ptr := unsafe { kp + kv_head }
				for time in 0 .. n_pos {
					scores[time] = (qv * load_f32x8_ptr(k_ptr)).sum() * scale
					k_ptr = unsafe { k_ptr + kv_size }
				}
				simd_softmax_in_place(mut scores, n_pos)
				mut out_v := simd.splat_f32x8(0)
				mut v_ptr := unsafe { vp + kv_head }
				mut t := 0
				for ; t + 4 <= n_pos; t += 4 {
					unsafe {
						out_v = out_v + load_f32x8_ptr(v_ptr) * simd.splat_f32x8(sp[t])
						out_v = out_v + load_f32x8_ptr(v_ptr + kv_size) * simd.splat_f32x8(sp[t + 1])
						out_v = out_v +
							load_f32x8_ptr(v_ptr + 2 * kv_size) * simd.splat_f32x8(sp[t + 2])
						out_v = out_v +
							load_f32x8_ptr(v_ptr + 3 * kv_size) * simd.splat_f32x8(sp[t + 3])
						v_ptr += 4 * kv_size
					}
				}
				for ; t < n_pos; t++ {
					unsafe {
						out_v = out_v + load_f32x8_ptr(v_ptr) * simd.splat_f32x8(sp[t])
						v_ptr += kv_size
					}
				}
				store_f32x8_ptr(unsafe { rp + q_start }, out_v)
			}
			return
		}
		unsafe {
			C.memset(rp, 0, uint(c.q_size) * sizeof(f32))
		}
		for head in 0 .. c.heads {
			q_start := head * head_size
			q_ptr := unsafe { qp + q_start }
			kv_head := (head / group_size) * head_size
			mut k_ptr := unsafe { kp + kv_head }
			for time in 0 .. n_pos {
				scores[time] = simd_dot_f32(q_ptr, k_ptr, head_size) * scale
				k_ptr = unsafe { k_ptr + kv_size }
			}
			simd_softmax_in_place(mut scores, n_pos)
			out_ptr := unsafe { rp + q_start }
			mut v_ptr := unsafe { vp + kv_head }
			for time in 0 .. n_pos {
				w := scores[time]
				wv := simd.splat_f32x8(w)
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
				v_ptr = unsafe { v_ptr + kv_size }
			}
		}
		return
	}

	attention_rows_into(query, DenseKvRows{ keys: keys, values: values }, c, n_pos, mask,
		mut result, mut scores)
}

// Share the SIMD reduction and mask handling across dense and compact KV.
// The F32 fast paths above and FlashAttention still read contiguous F32 rows.
@[direct_array_access]
fn attention_rows_into[T](query []f32, rows T, c Config, n_pos int, mask AttentionMask, mut result []f32, mut scores []f32) {
	mut scratch := unsafe { scores[n_pos..] }
	$if T is PackedKvRows {
		scratch = scratch[..c.head_size]
	}
	scale := causal_attention_scale(c)
	group_size := c.heads / c.kv_heads
	head_size := c.head_size
	attention_cap := c.gemma.attention_cap
	qp := unsafe { &f32(query.data) }
	rp := unsafe { &f32(result.data) }
	unsafe {
		C.memset(rp, 0, uint(c.q_size) * sizeof(f32))
	}
	inverse_cap := if attention_cap > 0 { f32(1) / attention_cap } else { f32(0) }
	for head in 0 .. c.heads {
		q_start := head * head_size
		q_ptr := unsafe { qp + q_start }
		kv_head := head / group_size
		for time in 0 .. n_pos {
			row := if mask.rows.len > 0 { mask.rows[time] } else { time }
			if mask.cells.len > 0 && mask.cells[row].position < mask.first_position {
				scores[time] = f32(math.inf(-1))
				continue
			}
			k_head := rows.head(row, kv_head, c, 0, mut scratch)
			score := simd_dot_f32(q_ptr, unsafe { &f32(k_head.data) }, head_size) * scale
			scores[time] = if attention_cap > 0 {
				attention_cap * f32(math.tanh(score * inverse_cap))
			} else {
				score
			}
			if c.alibi_slopes.len > 0 {
				key_position := if mask.cells.len > 0 { mask.cells[row].position } else { time }
				scores[time] -= c.alibi_slopes[head] * f32(math.abs(mask.query_position - key_position))
			}
		}
		simd_softmax_in_place(mut scores, n_pos)
		out_ptr := unsafe { rp + q_start }
		for time in 0 .. n_pos {
			w := scores[time]
			row := if mask.rows.len > 0 { mask.rows[time] } else { time }
			v_head := rows.head(row, kv_head, c, 1, mut scratch)
			v_ptr := unsafe { &f32(v_head.data) }
			wv := simd.splat_f32x8(w)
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

fn (layer &AttentionWeights) project(normed []f32, c Config, position int, context int, cache_offset int, window int, cosine []f32, sine []f32, mut cache KvCache, mut backend Projector) ![]f32 {
	stride, row := if isnil(cache.shared) {
		context, position
	} else {
		cache.shared.capacity, cache.shared_rows[position]
	}
	layer_start := cache_offset * stride
	q, gate := layer.cache_query(normed, c, layer_start, row, cosine, sine,
		mut cache, mut backend)!
	return layer.project_cached(q, gate, c, position, position + 1, layer_start, window, cache, mut backend)
}

fn (layer &AttentionWeights) project_handle_into(normed []f32, c Config, position int, context int, cache_offset int, window int, cosine []f32, sine []f32, mut cache KvCache, mut backend ProjectorHandle, mut out []f32) ! {
	stride, row := if isnil(cache.shared) {
		context, position
	} else {
		cache.shared.capacity, cache.shared_rows[position]
	}
	layer_start := cache_offset * stride
	q_len := if c.delta.interval > 0 { 2 * c.q_size } else { c.q_size }
	ensure_f32_buf(mut backend.scratch.q, q_len)
	ensure_f32_buf(mut backend.scratch.k, c.kv_size)
	ensure_f32_buf(mut backend.scratch.v, c.kv_size)
	mut q := unsafe { backend.scratch.q }
	mut k := unsafe { backend.scratch.k }
	mut v := unsafe { backend.scratch.v }
	layer.project_qkv_into(normed, c, mut backend, mut q, mut k, mut v)!
	mut gate := []f32{}
	if c.delta.interval > 0 {
		gate = []f32{len: c.q_size}
		for head in 0 .. c.heads {
			start := head * c.head_size
			for j in 0 .. c.head_size {
				q[start + j] = q[2 * start + j]
				gate[start + j] = q[2 * start + c.head_size + j]
			}
		}
		q = unsafe { q[..c.q_size] }
	}
	if c.qkv_clamp > 0 {
		clamp_projection(mut q, c.qkv_clamp)
		clamp_projection(mut k, c.qkv_clamp)
		clamp_projection(mut v, c.qkv_clamp)
	}
	if layer.q_norm.len > 0 && !c.qk_norm_after_rope {
		round_variance := c.gemma.query_scale > 0 || c.qwen3vl.rope_axes.len > 0
		rms_norm_heads(mut q, layer.q_norm, c.epsilon, round_variance: round_variance)
		rms_norm_heads(mut k, layer.k_norm, c.epsilon, round_variance: round_variance)
	}
	rotate(mut q, c.head_size, c.rope_layout, cosine, sine)
	rotate(mut k, c.head_size, c.rope_layout, cosine, sine)
	if c.qk_norm_after_rope {
		rms_norm_heads(mut q, layer.q_norm, c.epsilon, round_variance: true)
		rms_norm_heads(mut k, layer.k_norm, c.epsilon, round_variance: true)
	}
	if c.gemma.query_scale > 0 {
		float32.scal_unitary(c.gemma.query_scale, mut q)
	} else if c.phi3 || c.prescale_query {
		float32.scal_unitary(f32(1) / math.sqrtf(f32(c.head_size)), mut q)
	}
	cache.write_kv(layer_start, row, c, k, v)!

	if isnil(cache.shared) && cache.cells.len == 0 && !isnil(layer.wo) {
		if plan := backend.plan {
			if layer.wo.name in plan.attention.buffers {
				mut attended := backend.device_attention(layer.wo.name, q, c, position, layer_start,
					window, cache, &plan.attention)!
				for i, value in gate {
					attended[i] *= sigmoid(value)
				}
				if layer.sub_norm.len > 0 {
					attended = rms_norm(attended, layer.sub_norm, c.epsilon, round_variance: true)
				}
				backend.project_into(layer.wo, attended, mut out)!
				add_bias(mut out, layer.o_bias)
				return
			}
		}
	}

	ensure_f32_buf(mut backend.scratch.attended, c.q_size)
	ensure_f32_cap(mut backend.scratch.scores, cache.kv_type.score_buffer_len(position + 1, c.head_size))
	mut attended := unsafe { backend.scratch.attended }
	mut scores := unsafe { backend.scratch.scores }
	if isnil(cache.shared) {
		attend_dense_cache_into_pool(q, c, position, position + 1, layer_start, window, cache,
			mut attended, mut scores, backend.pool, backend.threads)
	} else {
		end := layer_start + cache.shared.capacity * c.kv_size
		attention_into_pool(q, unsafe { cache.shared.keys[layer_start..end] },
			unsafe { cache.shared.values[layer_start..end] }, c, position, AttentionMask{
				cells:          if window > 0 || c.alibi_slopes.len > 0 {
					cache.shared.cells
				} else {
					[]CacheCell{}
				}
				rows:           cache.shared_rows
				query_position: cache.logical_position(position)
				first_position: if window > 0 {
					cache.logical_position(position) + 1 - window
				} else {
					0
				}
			}, mut attended, mut scores, backend.pool, backend.threads)
	}
	for i, value in gate {
		attended[i] *= sigmoid(value)
	}
	if layer.sub_norm.len > 0 {
		ensure_f32_buf(mut backend.scratch.q, c.q_size)
		mut sub_normed := unsafe { backend.scratch.q }
		rms_norm_into(attended, layer.sub_norm, c.epsilon, RmsNormOptions{
			round_variance: true
		}, mut sub_normed)
		backend.project_into(layer.wo, sub_normed, mut out)!
	} else {
		backend.project_into(layer.wo, attended, mut out)!
	}
	add_bias(mut out, layer.o_bias)
}

fn (layer &AttentionWeights) cache_query(normed []f32, c Config, base int, row int, cosine []f32, sine []f32, mut cache KvCache, mut backend Projector) !([]f32, []f32) {
	q, k, v, gate := layer.positioned_qkv(normed, c, cosine, sine, mut backend)!
	cache.write_kv(base, row, c, k, v)!
	return q, gate
}

@[direct_array_access]
fn (mut cache KvCache) write_kv(base int, row int, c Config, k []f32, v []f32) ! {
	if cache.kv_type != .fp32 {
		start := cache.packed_offset(base, row, c)
		cache.kv_type.pack_row(mut cache.packed[start..], k, v, c.head_size)!
		return
	}
	token_start := base + row * c.kv_size
	bytes := uint(k.len) * sizeof(f32)
	if isnil(cache.shared) {
		unsafe {
			C.memcpy(&f32(cache.keys.data) + token_start, k.data, bytes)
			C.memcpy(&f32(cache.values.data) + token_start, v.data, bytes)
		}
	} else {
		unsafe {
			C.memcpy(&f32(cache.shared.keys.data) + token_start, k.data, bytes)
			C.memcpy(&f32(cache.shared.values.data) + token_start, v.data, bytes)
		}
	}
}

fn (layer &AttentionWeights) positioned_qkv(normed []f32, c Config, cosine []f32, sine []f32, mut backend Projector) !([]f32, []f32, []f32, []f32) {
	mut q, mut k, mut v := layer.project_qkv(normed, c, mut backend)!
	mut gate := []f32{}
	if c.delta.interval > 0 {
		// Qwen3.5 stores query and output gate consecutively within each head.
		gate = []f32{len: c.q_size}
		for head in 0 .. c.heads {
			start := head * c.head_size
			for j in 0 .. c.head_size {
				q[start + j] = q[2 * start + j]
				gate[start + j] = q[2 * start + c.head_size + j]
			}
		}
		q = unsafe { q[..c.q_size] }
	}
	if c.qkv_clamp > 0 {
		clamp_projection(mut q, c.qkv_clamp)
		clamp_projection(mut k, c.qkv_clamp)
		clamp_projection(mut v, c.qkv_clamp)
	}
	if layer.q_norm.len > 0 && !c.qk_norm_after_rope {
		round_variance := c.gemma.query_scale > 0 || c.qwen3vl.rope_axes.len > 0
		rms_norm_heads(mut q, layer.q_norm, c.epsilon, round_variance: round_variance)
		rms_norm_heads(mut k, layer.k_norm, c.epsilon, round_variance: round_variance)
	}
	rotate(mut q, c.head_size, c.rope_layout, cosine, sine)
	rotate(mut k, c.head_size, c.rope_layout, cosine, sine)
	if c.qk_norm_after_rope {
		rms_norm_heads(mut q, layer.q_norm, c.epsilon, round_variance: true)
		rms_norm_heads(mut k, layer.k_norm, c.epsilon, round_variance: true)
	}
	if c.gemma.query_scale > 0 {
		float32.scal_unitary(c.gemma.query_scale, mut q)
	} else if c.phi3 || c.prescale_query {
		float32.scal_unitary(f32(1) / math.sqrtf(f32(c.head_size)), mut q)
	}
	return q, k, v, gate
}

fn clamp_projection(mut values []f32, limit f32) {
	for i, value in values {
		values[i] = math.clamp(value, -limit, limit)
	}
}

fn (layer &AttentionWeights) project_cached(query []f32, gate []f32, c Config, position int, end_position int, layer_start int, window int, cache &KvCache, mut backend Projector) ![]f32 {
	mut attended := layer.attend_cached(query, c, position, end_position, layer_start, window, cache, mut backend)!
	return layer.finish_attention(mut attended, gate, c, mut backend)
}

fn (layer &AttentionWeights) attend_cached(query []f32, c Config, position int, end_position int, layer_start int, window int, cache &KvCache, mut backend Projector) ![]f32 {
	if isnil(cache.shared) && cache.cells.len == 0 && end_position == position + 1 && !isnil(layer.wo) {
		if mut backend is ProjectorHandle {
			if plan := backend.plan {
				if layer.wo.name in plan.attention.buffers {
					return backend.device_attention(layer.wo.name, query, c, position, layer_start, window, cache, &plan.attention)
				}
			}
		}
	}
	return if isnil(cache.shared) {
		attend_dense_cache(query, c, position, end_position, layer_start, window, cache)
	} else {
		end := layer_start + cache.shared.capacity * c.kv_size
		attention(query, unsafe { cache.shared.keys[layer_start..end] },
			unsafe { cache.shared.values[layer_start..end] }, c, end_position - 1,
			cells:          if window > 0 || c.alibi_slopes.len > 0 {
				cache.shared.cells
			} else {
				[]CacheCell{}
			}
			rows:           cache.shared_rows
			query_position: cache.logical_position(position)
			first_position: if window > 0 {
				cache.logical_position(position) + 1 - window
			} else {
				0
			}
		)
	}
}

fn (layer &AttentionWeights) finish_attention(mut attended []f32, gate []f32, c Config, mut backend Projector) ![]f32 {
	for i, value in gate {
		attended[i] *= sigmoid(value)
	}
	if layer.sub_norm.len > 0 {
		attended = rms_norm(attended, layer.sub_norm, c.epsilon, round_variance: true)
	}
	mut output := backend.project(layer.wo, attended)!
	add_bias(mut output, layer.o_bias)
	return output
}

fn attend_dense_cache(query []f32, c Config, position int, end_position int, layer_start int, window int, cache &KvCache) []f32 {
	mut result := []f32{len: c.q_size}
	mut scores := []f32{len: cache.kv_type.score_buffer_len(end_position, c.head_size)}
	attend_dense_cache_into(query, c, position, end_position, layer_start, window, cache, mut result,
		mut scores)
	return result
}

fn attend_dense_cache_into(query []f32, c Config, position int, end_position int, layer_start int, window int, cache &KvCache, mut result []f32, mut scores []f32) {
	attend_dense_cache_into_pool(query, c, position, end_position, layer_start, window, cache,
		mut result, mut scores, unsafe { nil }, 0)
}

fn attend_dense_cache_into_pool(query []f32, c Config, position int, end_position int, layer_start int, window int, cache &KvCache, mut result []f32, mut scores []f32, pool &ProjectionPool, thread_limit int) {
	end := layer_start + end_position * c.kv_size
	mut first := 0
	mut first_position := 0
	mut cells := []CacheCell{}
	if window > 0 {
		if cache.cells.len > 0 {
			cells = cache.cells[..end_position]
			first_position = cache.logical_position(position) + 1 - window
		} else {
			first = math.max(0, position + 1 - window)
		}
	}
	if c.alibi_slopes.len > 0 && cache.cells.len > 0 {
		cells = cache.cells[..end_position]
	}
	mask := AttentionMask{
		cells:          cells
		first_position: first_position
		query_position: cache.logical_position(position)
	}
	if cache.kv_type != .fp32 {
		begin := cache.packed_offset(layer_start, first, c)
		limit := cache.packed_offset(layer_start, end_position, c)
		rows := PackedKvRows{
			data:  cache.packed[begin..limit]
			kind:  cache.kv_type
			words: cache.kv_type.head_words(c.head_size)
		}
		attention_rows_into(query, rows, c, end_position - first, mask, mut result, mut scores)
		return
	}
	start := layer_start + first * c.kv_size
	attention_into_pool(query, unsafe { cache.keys[start..end] }, unsafe { cache.values[start..end] },
		c, end_position - first - 1, mask, mut result, mut scores, pool, thread_limit)
}

@[params]
struct DecoderInput {
	rope      ?MropePosition
	deepstack []f32
}

fn (m &Model) forward_scratch(id int, position int, context int, need_logits bool, mut cache KvCache, mut backend ProjectorHandle, input DecoderInput) ![]f32 {
	embedding := m.forward_embedding_scratch(id, position, context, need_logits, mut cache,
		mut backend, input)!
	if !need_logits {
		return []f32{}
	}
	return m.project_logits_scratch(embedding, mut backend)
}

fn (m &Model) forward(id int, position int, context int, need_logits bool, mut cache KvCache, mut backend ProjectorHandle, input DecoderInput) ![]f32 {
	embedding := m.forward_embedding_scratch(id, position, context, need_logits, mut cache,
		mut backend, input)!
	if !need_logits {
		return []f32{}
	}
	return m.project_logits(embedding, mut backend)
}

fn (m &Model) project_logits_scratch(embedding []f32, mut backend ProjectorHandle) ![]f32 {
	ensure_f32_buf(mut backend.scratch.logits, m.classifier.rows)
	mut logits := unsafe { backend.scratch.logits }
	backend.project_into(m.classifier, embedding, mut logits)!
	add_bias(mut logits, m.classifier_bias)
	softcap := m.config.gemma.logit_softcap
	if softcap > 0 {
		inverse_cap := f32(1) / softcap
		for i, value in logits {
			logits[i] = softcap * f32(math.tanh(value * inverse_cap))
		}
	}
	return logits
}

fn (m &Model) project_logits(embedding []f32, mut backend ProjectorHandle) ![]f32 {
	logits := m.project_logits_scratch(embedding, mut backend)!
	return logits.clone()
}

fn rope_angles_into(frequencies []f64, position int, mut cosine []f32, mut sine []f32) {
	pos := f64(position)
	for i, frequency in frequencies {
		angle := frequency * pos
		cosine[i] = f32(math.cos(angle))
		sine[i] = f32(math.sin(angle))
	}
}

fn rope_angles(frequencies []f64, position int) ([]f32, []f32) {
	mut cosine := []f32{len: frequencies.len}
	mut sine := []f32{len: frequencies.len}
	rope_angles_into(frequencies, position, mut cosine, mut sine)
	return cosine, sine
}

@[params]
struct RopeAngleOptions {
	amplitude         f32 = 1
	frequency_factors []f32
}

fn ggml_rope_angles(width int, base f32, factor f32, position int, options RopeAngleOptions) ([]f32, []f32) {
	mut cosine := []f32{len: width / 2}
	mut sine := []f32{len: width / 2}
	step := math.powf(base, -2.0 / f32(width))
	scale := f32(1) / factor
	mut theta := f32(position)
	for i in 0 .. cosine.len {
		divisor := if options.frequency_factors.len == 0 {
			f32(1)
		} else {
			options.frequency_factors[i]
		}
		angle := (theta / divisor) * scale
		cosine[i] = math.cosf(angle) * options.amplitude
		sine[i] = math.sinf(angle) * options.amplitude
		theta *= step
	}
	return cosine, sine
}

fn (m &Model) forward_embedding_scratch(id int, position int, context int, need_output bool, mut cache KvCache, mut backend ProjectorHandle, input DecoderInput) ![]f32 {
	c := m.config
	ensure_f32_buf(mut backend.scratch.x, c.dim)
	mut x := unsafe { backend.scratch.x }
	backend.embedding_into(m.embedding, id, mut x)!
	if m.embedding_norm.len > 0 {
		ensure_f32_buf(mut backend.scratch.normed, c.dim)
		mut normed := unsafe { backend.scratch.normed }
		normalize_into(x, m.embedding_norm, m.embedding_norm_bias, c.epsilon, RmsNormOptions{},
			mut normed)
		unsafe {
			C.memcpy(x.data, normed.data, uint(c.dim) * sizeof(f32))
		}
	}
	if c.gemma.embedding_scale > 0 {
		float32.scal_unitary(c.gemma.embedding_scale, mut x)
	}
	if c.gemma4.layers.len > 0 {
		return m.forward_gemma4(mut x, id, position, context, need_output, mut cache, mut backend)
	}
	if !isnil(m.position_embedding) {
		ensure_f32_buf(mut backend.scratch.normed, c.dim)
		mut pos_row := unsafe { backend.scratch.normed }
		m.position_embedding.row_into(cache.logical_position(position), mut pos_row)
		simd_add_in_place(mut x, pos_row)
	}
	return m.forward_hidden_scratch(mut x, position, context, need_output, mut cache, mut backend,
		input)
}

fn (m &Model) forward_embedding(id int, position int, context int, need_output bool, mut cache KvCache, mut backend ProjectorHandle, input DecoderInput) ![]f32 {
	out := m.forward_embedding_scratch(id, position, context, need_output, mut cache, mut backend,
		input)!
	return if need_output { out.clone() } else { out }
}

fn (m &Model) decoder_angles(position int, context int, rope ?MropePosition) ([]f32, []f32) {
	c := m.config
	return if c.phi3 {
		ggml_rope_angles(c.rope_width, c.rope_base, c.rope_factor, position,
			amplitude:         c.phi3_rope.amplitude
			frequency_factors: c.phi3_rope.factors(context)
		)
	} else if c.gemma.embedding_scale > 0 || c.bitnet {
		ggml_rope_angles(c.rope_width, c.rope_base, c.rope_factor, position)
	} else if c.qwen3vl.rope_axes.len > 0 {
		c.qwen3vl.angles(c.rope_base, rope or { mrope_text_position(position) })
	} else {
		rope_angles(m.rope_freq, position)
	}
}

fn (m &Model) forward_hidden(mut x []f32, position int, context int, need_output bool, mut cache KvCache, mut backend ProjectorHandle, input DecoderInput) ![]f32 {
	out := m.forward_hidden_scratch(mut x, position, context, need_output, mut cache, mut backend,
		input)!
	return if need_output { out.clone() } else { out }
}

fn (m &Model) forward_hidden_scratch(mut x []f32, position int, context int, need_output bool, mut cache KvCache, mut backend ProjectorHandle, input DecoderInput) ![]f32 {
	c := m.config
	norm_options := RmsNormOptions{
		round_variance: c.gemma.embedding_scale > 0 || c.qwen3vl.rope_axes.len > 0 || c.phi3 || c.bitnet
	}
	logical_position := cache.logical_position(position)
	cosine, sine := if !c.phi3 && c.gemma.embedding_scale == 0 && !c.bitnet
		&& c.qwen3vl.rope_axes.len == 0 {
		ensure_f32_buf(mut backend.scratch.cosine, m.rope_freq.len)
		ensure_f32_buf(mut backend.scratch.sine, m.rope_freq.len)
		rope_angles_into(m.rope_freq, logical_position, mut backend.scratch.cosine, mut backend.scratch.sine)
		backend.scratch.cosine, backend.scratch.sine
	} else {
		m.decoder_angles(logical_position, context, input.rope)
	}
	local_cosine, local_sine := if c.gemma.sliding_window > 0 {
		ggml_rope_angles(c.rope_width, c.gemma.local_rope_base, c.gemma.local_rope_factor,
			logical_position)
	} else {
		[]f32{}, []f32{}
	}

	ensure_f32_buf(mut backend.scratch.normed, c.dim)
	ensure_f32_buf(mut backend.scratch.attn_out, c.dim)
	ensure_f32_buf(mut backend.scratch.ffn_out, c.dim)

	empty_f32 := []f32{}
	mut cache_offset := 0
	mut rollback_offset := cache.rollback.slot * cache.rollback.stride
	for index, layer in m.layers {
		mut normed := unsafe { backend.scratch.normed }
		normalize_into(x, layer.attn_norm, layer.attn_norm_bias, c.epsilon, norm_options, mut normed)
		mut projected := unsafe { backend.scratch.attn_out }
		if c.delta.recurrent(index) {
			mut replay := []f32{}
			if cache.rollback.slots > 0 && cache.rollback.slot >= 0 {
				end := rollback_offset + c.delta.rollback_width()
				replay = unsafe { cache.rollback.steps[rollback_offset..end] }
				rollback_offset = end
			}
			res := layer.delta.project(normed, c.delta, c.epsilon, mut cache.recurrent[index],
				mut backend, mut replay)!
			unsafe {
				C.memcpy(projected.data, res.data, uint(c.dim) * sizeof(f32))
			}
		} else if c.short_conv.recurrent(index) {
			res := layer.short_conv.project(normed, c.short_conv.kernel, mut cache.recurrent[index],
				mut backend)!
			unsafe {
				C.memcpy(projected.data, res.data, uint(c.dim) * sizeof(f32))
			}
		} else {
			layer_cosine, layer_sine := if !c.layer_uses_rope(index) {
				empty_f32, empty_f32
			} else if layer.window > 0 {
				local_cosine, local_sine
			} else {
				cosine, sine
			}
			layer.attention.project_handle_into(normed, c, position, context, cache_offset,
				layer.window, layer_cosine, layer_sine, mut cache, mut backend, mut projected)!
			cache_offset += c.kv_size
		}
		layer.finish_scratch(mut x, projected, c, index, norm_options, empty_f32, normed, mut backend)!
		if index < c.qwen3vl.deepstack_layers && input.deepstack.len > 0 {
			start := index * c.dim
			simd_add_in_place(mut x, input.deepstack[start..start + c.dim])
		}
	}

	if !need_output {
		return []f32{}
	}
	mut final_normed := unsafe { backend.scratch.normed }
	normalize_into(x, m.norm, m.norm_bias, c.epsilon, norm_options, mut final_normed)
	return final_normed
}

fn (c Config) layer_uses_rope(index int) bool {
	return c.rope_skip_interval == 0 || (index + 1) % c.rope_skip_interval != 0
}

fn (layer &Layer) finish_scratch(mut x []f32, projected []f32, c Config, index int, norm_options RmsNormOptions, per_layer_input []f32, attention_input []f32, mut backend ProjectorHandle) ! {
	mut attention_output := unsafe { projected }
	if layer.post_attn_norm.len > 0 {
		rms_norm_into(attention_output, layer.post_attn_norm, c.epsilon, norm_options,
			mut attention_output)
	}
	if c.parallel_ffn == .none {
		simd_add_in_place(mut x, attention_output)
	}
	ffn_input := if c.parallel_ffn == .attention_input {
		attention_input
	} else {
		mut normed := unsafe { backend.scratch.normed }
		normalize_into(x, layer.ffn_norm, layer.ffn_norm_bias, c.epsilon, norm_options, mut normed)
		normed
	}
	ffn := layer.ffn
	mut down := unsafe { backend.scratch.ffn_out }
	match ffn {
		DenseFfn { ffn.project_into(ffn_input, mut backend, mut down)! }
		GeluFfn {
			res := ffn.project(ffn_input, mut backend)!
			unsafe { C.memcpy(down.data, res.data, uint(c.dim) * sizeof(f32)) }
		}
		MoeFfn {
			ffn.project_into(ffn_input, c, mut backend, mut down)!
		}
		Gemma4Moe {
			res := ffn.project(ffn_input, x, c, mut backend)!
			unsafe { C.memcpy(down.data, res.data, uint(c.dim) * sizeof(f32)) }
		}
		UngatedFfn {
			res := ffn.project(ffn_input, mut backend)!
			unsafe { C.memcpy(down.data, res.data, uint(c.dim) * sizeof(f32)) }
		}
	}
	if layer.post_ffn_norm.len > 0 {
		rms_norm_into(down, layer.post_ffn_norm, c.epsilon, norm_options, mut down)
	}
	if c.parallel_ffn == .none {
		simd_add_in_place(mut x, down)
	} else {
		for i, value in attention_output {
			x[i] += value + down[i]
		}
	}
	if !isnil(layer.input_embedding.gate) {
		layer.input_embedding.apply(mut x, per_layer_input, c.epsilon, mut backend)!
	}
	if scale := layer.output_scale {
		float32.scal_unitary(scale, mut x)
	}
	if !isnil(backend.control_vector) {
		backend.control_vector.apply(index, mut x)
	}
}

fn (layer &Layer) finish(mut x []f32, projected []f32, c Config, index int, norm_options RmsNormOptions, per_layer_input []f32, attention_input []f32, mut backend ProjectorHandle) ! {
	ensure_f32_buf(mut backend.scratch.normed, c.dim)
	ensure_f32_buf(mut backend.scratch.ffn_out, c.dim)
	layer.finish_scratch(mut x, projected, c, index, norm_options, per_layer_input, attention_input,
		mut backend)!
}
