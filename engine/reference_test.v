module engine

import crypto.sha256
import json2
import math
import os

const reference_revision = '1579b02545274244eb159d204218d8dfab37baf0'

struct ReferenceScore {
	id    int
	logit f32
}

struct ReferenceFrame {
	next   int
	scores []ReferenceScore
}

struct ReferenceCase {
	reference string
	file      string
	sha256    string
	prompt    string
	context   int
	tokens    []int
	eog       []int
	frames    []ReferenceFrame
}

struct CacheReferenceOperation {
	name     string
	id       int
	start    int
	end      int
	argument int
}

struct CacheReferenceFrame {
	bounds   [][]int
	position int
	next     int
	scores   []ReferenceScore
}

struct CacheReference {
	reference      string
	file           string
	sha256         string
	prompt         string
	context        int
	tokens         []int
	operations     []CacheReferenceOperation
	frames         []CacheReferenceFrame
	rollback_slots int
}

fn compare_cache_reference(name string, models string, logit_limit f32, shared_capacity int) ! {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', name + '.json')
	spec := json2.decode[CacheReference](os.read_file(fixture)!)!
	assert spec.reference == reference_revision
	assert spec.operations.len > 0 && spec.operations.len == spec.frames.len
	path := os.join_path(models, spec.file)
	assert reference_digest(path)! == spec.sha256
	mut model := open_model(path,
		backend:         reference_backend()
		max_cache_bytes: if spec.context > 1024 {
			u64(3200) * 1024 * 1024
		} else {
			cache_byte_limit
		}
	)!
	defer { model.close() or { panic(err) } }
	tokens := model.tokenize(spec.prompt, 64)!
	assert tokens == spec.tokens
	mut capacities := map[int]int{}
	for op in spec.operations {
		capacities[op.id] = spec.context
	}
	mut batch := if shared_capacity > 0 {
		model.new_shared_batch_context(capacities, shared_capacity)!
	} else {
		model.new_batch_context(capacities, recurrent_rollback_slots: spec.rollback_slots)!
	}
	defer { batch.close() }
	mut max_error := f32(0)
	mut outputs := 0
	for index, op in spec.operations {
		frame := spec.frames[index]
		match op.name {
			'prefill' { batch.decode(tokens.map(BatchToken{ sequence_id: op.id, token_id: it }))! }
			'chunk' {
				batch.decode(tokens[op.start..op.end].map(BatchToken{ sequence_id: op.id, token_id: it }))!
			}
			'prefill-shared' {
				batch.decode(tokens.map(BatchToken{ sequence_id: op.id, token_id: it, shared_with: [op.start] }))!
			}
			'share' { batch.share_sequence_range(op.id, op.argument, op.start, op.end)! }
			'remove' { batch.remove_sequence_range(op.id, op.start, op.end)! }
			'rewind' {
				_, last := batch.sequence_position_range(op.id)!
				batch.remove_sequence_range(op.id, last + 1 - op.start, -1)!
			}
			'reject-rewind' {
				_, last := batch.sequence_position_range(op.id)!
				mut rejected := false
				batch.remove_sequence_range(op.id, last + 1 - op.start, -1) or {
					assert err.msg().contains('latest decode chunk')
					rejected = true
				}
				assert rejected
			}
			'keep' { batch.keep_sequence(op.id)! }
			'shift' { batch.shift_sequence_positions(op.id, op.start, op.end, op.argument)! }
			'divide' { batch.divide_sequence_positions(op.id, op.start, op.end, op.argument)! }
			'decode', 'decode-shared' {
				members := if op.name == 'decode-shared' { [op.start] } else { []int{} }
				result := batch.decode([BatchToken{ sequence_id: op.id, token_id: op.argument, output: true, shared_with: members }])!
				assert result.len == 1 && result[0].position == frame.position
				assert result[0].sequence_id == op.id && result[0].shared_with == members
				mut logits := result[0].logits.clone()
				greedy := sample(mut logits, 0)!
				if greedy != frame.next {
					eprintln('${name} reference scores ${frame.scores}, V greedy logit ${logits[greedy]}, V logit at reference ID ${logits[frame.next]}')
				}
				assert greedy == frame.next, '${name}: greedy token at operation ${index}'
				assert frame.scores.len == 16
				for score in frame.scores {
					delta := math.abs(logits[score.id] - score.logit)
					max_error = math.max(max_error, delta)
					assert delta <= logit_limit, '${name}: operation ${index}, token ${score.id}, expected ${score.logit}, got ${logits[score.id]}'
				}
				outputs++
			}
			else { return error('unknown cache operation ${op.name}') }
		}
		for id, _ in capacities {
			first, last := batch.sequence_position_range(id)!
			assert [first, last] == frame.bounds[id], '${name}: bounds at operation ${index} for sequence ${id}'
		}
		if name in ['cache', 'cache-gemma4'] && op.name in ['shift', 'divide', 'remove'] {
			state := batch.save_sequence(op.id)!
			batch.reset_sequence(op.id)!
			batch.restore_sequence(op.id, state)!
			restored := batch.save_sequence(op.id)!
			assert restored == state
		}
	}
	assert outputs > 0
	eprintln('${name}: ${outputs} greedy IDs matched, maximum sampled logit error ${max_error}')
}

fn test_batch_cache_edits_match_pinned_reference() ! {
	compare_cache_reference('cache', os.join_path(@VMODROOT, 'models'), 0.001, 0)!
	models := os.getenv('LLAMA_V_CACHE_EDIT_MODELS')
	if models != '' {
		compare_cache_reference('cache-swa', models, 2.25, 0)!
		compare_cache_reference('cache-longrope', models, 2.5, 0)!
	}
}

fn test_shared_batch_cache_matches_pinned_reference() ! {
	compare_cache_reference('cache-shared', os.join_path(@VMODROOT, 'models'), 0.001, 16)!
	models := os.getenv('LLAMA_V_CACHE_EDIT_MODELS')
	if models != '' {
		compare_cache_reference('cache-swa', models, 2.25, 32)!
		compare_cache_reference('cache-longrope', models, 2.5, 16)!
	}
}

fn test_recurrent_rollback_matches_pinned_reference() ! {
	models := os.getenv('LLAMA_V_RECURRENT_ROLLBACK_MODELS')
	if models != '' {
		compare_cache_reference('cache-rollback-qwen35', models, 0.5, 0)!
		compare_cache_reference('cache-rollback-lfm2', models, 0.6, 0)!
	}
}

fn test_compact_gguf_matches_pinned_reference() ! {
	models := os.getenv('LLAMA_V_COMPACT_MODELS')
	if models != '' {
		compare_reference('compact-model', models, f32(0.05))!
	}
}

fn test_affine_ggufs_match_pinned_reference() ! {
	models := os.getenv('LLAMA_V_AFFINE_MODELS')
	if models != '' {
		compare_reference('stories-q4-1', models, f32(0.15))!
		compare_reference('stories-q5-1', models, f32(0.03))!
	}
}

fn test_iq1_ggufs_match_pinned_reference() ! {
	models := os.getenv('LLAMA_V_IQ1_MODELS')
	if models != '' {
		compare_reference('iq1-model', models, f32(0.05))!
		compare_reference('smollm-iq1-s', models, f32(1.1))!
		compare_reference('smollm-iq1-m', models, f32(1.75))!
	}
}

fn test_iq2_ggufs_match_pinned_reference() ! {
	models := os.getenv('LLAMA_V_IQ2_MODELS')
	if models != '' {
		compare_reference('iq2-model', models, f32(0.05))!
		compare_reference('smollm-iq2-xxs', models, f32(0.9))!
		xs_limit := if reference_backend() == .opencl { f32(1.4) } else { f32(1.0) }
		compare_reference('smollm-iq2-xs', models, xs_limit)!
	}
}

fn test_iq3_ggufs_match_pinned_reference() ! {
	models := os.getenv('LLAMA_V_IQ3_MODELS')
	if models != '' {
		compare_reference('iq3-model', models, f32(0.05))!
		compare_reference('smollm-iq3-xxs', models, f32(1.5))!
		compare_reference('smollm-iq3-s', models, f32(1.5))!
		compare_reference('smollm-iq2-s', models, f32(1.5))!
	}
}

fn test_ternary_gguf_matches_pinned_reference() ! {
	models := os.getenv('LLAMA_V_TERNARY_MODELS')
	if models != '' {
		compare_reference('gpt2-tq1-0', models, f32(0.0001))!
		compare_reference('gpt2-tq2-0', models, f32(0.0001))!
	}
}

fn test_ternary_moe_matches_pinned_reference() ! {
	models := os.getenv('LLAMA_V_TERNARY_MOE_MODELS')
	if models != '' {
		compare_reference('moe-tq1-0', models, f32(0.15))!
		compare_reference('moe-tq2-0', models, f32(0.15))!
	}
}

fn test_bitnet_matches_pinned_reference() ! {
	models := os.getenv('LLAMA_V_BITNET_MODELS')
	if models != '' {
		compare_reference('bitnet-large-q2-k', models, f32(0.16))!
		compare_reference('bitnet-large-tq2-0', models, f32(0.18))!
	}
}

fn reference_digest(path string) !string {
	mut file := os.open(path)!
	defer { file.close() }
	mut buffer := []u8{len: 1024 * 1024}
	mut digest := sha256.new()
	for {
		count := file.read(mut buffer) or {
			if err is os.Eof {
				break
			}
			return err
		}
		digest.write(buffer[..count])!
	}
	return digest.sum([]u8{}).hex()
}

fn check_draft_replay(name string, full_match bool) ! {
	path := os.join_path(@VMODROOT, 'tests', 'reference', name + '.json')
	fixture := json2.decode[ReferenceCase](os.read_file(path)!)!
	assert fixture.reference == reference_revision
	backend := if os.getenv('LLAMA_V_TEST_METAL') == '1' {
		Backend.metal
	} else if os.getenv('LLAMA_V_TEST_OPENCL') == '1' {
		Backend.opencl
	} else if os.getenv('LLAMA_V_DRAFT_VULKAN') == '1' {
		Backend.vulkan
	} else {
		Backend.cpu
	}
	mut model := open_model(os.join_path(@VMODROOT, 'models', fixture.file), backend: backend)!
	defer { model.close() or { panic(err) } }
	mut target := model.new_context(fixture.context, recurrent_rollback_slots: 3)!
	defer { target.close() }
	mut ordinary := model.new_context(fixture.context)!
	defer { ordinary.close() }
	target.decode(fixture.tokens)!
	ordinary.decode(fixture.tokens)!
	mut sampler := new_sampler()!
	mut draft := fixture.frames[..3].map(it.next)
	count := if full_match { 4 } else { 2 }
	if !full_match {
		draft[1] = (draft[1] + 1) % model.tokenizer.tokens.len
	}
	result := target.verify_draft(draft, mut sampler)!
	assert result.tokens == fixture.frames[..count].map(it.next)
	assert result.accepted == count - 1
	assert !result.ended
	ordinary_logits := ordinary.decode(result.tokens)!
	target_logits := target.logits()!
	assert target_logits == ordinary_logits
	assert target.position == ordinary.position
	advance := fixture.frames[count].next
	next_ordinary := ordinary.decode([advance])!
	next_target := target.decode([advance])!
	assert next_target == next_ordinary
}

fn test_draft_acceptance_and_partial_rollback_match_pinned_reference() ! {
	check_draft_replay('stories', true)!
	check_draft_replay('stories', false)!
	if os.getenv('LLAMA_V_EXTENDED_PARITY') == '1' {
		check_draft_replay('qwen35', false)!
	}
}

fn compare_reference(name string, models string, logit_budget ?f32) ! {
	compare_reference_with_greedy_budget(name, models, logit_budget, 0)!
}

fn reference_backend() Backend {
	if os.getenv('LLAMA_V_TEST_CUDA') == '1' {
		return .cuda
	}
	if os.getenv('LLAMA_V_TEST_METAL') == '1' {
		return .metal
	}
	if os.getenv('LLAMA_V_TEST_OPENCL') == '1' {
		return .opencl
	}
	if os.getenv('LLAMA_V_TEST_VULKAN') == '1' {
		return .vulkan
	}
	return .cpu
}

fn compare_reference_with_greedy_budget(name string, models string, logit_budget ?f32, greedy_budget int, options ModelOptions) ![]f32 {
	fixture := os.join_path(@VMODROOT, 'tests', 'reference', name + '.json')
	spec := json2.decode[ReferenceCase](os.read_file(fixture)!)!
	assert spec.reference == reference_revision
	assert spec.tokens.len > 0 && spec.frames.len > 0
	path := os.join_path(models, spec.file)
	digest := reference_digest(path)!
	assert digest == spec.sha256, 'SHA-256 for ${path}: expected ${spec.sha256}, got ${digest}'
	opts := ModelOptions{ ...options, backend: reference_backend() }
	mut model := open_model(path, opts)!
	defer { model.close() or { panic(err) } }
	prompt := model.tokenize(spec.prompt, spec.context)!
	assert prompt == spec.tokens
	mut eog := []int{}
	for id in 0 .. model.tokenizer.tokens.len {
		if model.tokenizer.is_end(id) {
			eog << id
		}
	}
	assert eog == spec.eog
	mut context := model.new_context(spec.context)!
	defer { context.close() }
	if options.host_kv_type != .fp32 {
		assert context.cache_bytes() <= options.max_cache_bytes
		eprintln('${name}: ${options.host_kv_type.label()} host KV + recurrent state ${offload_mib(context.cache_bytes())}, ${model.max_cache_positions()} positions within budget')
	}
	if options.gpu_attention {
		kind := options.gpu_kv_type or { options.host_kv_type }
		plan := context.backend.plan or { return error('missing GPU placement') }
		assert plan.attention.kv_type == kind && plan.attention.buffers.len > 0
	}
	mut logits := context.decode(prompt)!
	first_logits := logits
	mut max_error := f32(0)
	mut mismatches := 0
	for i, frame in spec.frames {
		assert frame.scores.len > 0
		actual := sample(mut logits, 0)!
		if actual != frame.next {
			mismatches++
			assert frame.scores.any(it.id == actual), '${name} frame ${i} left the reference top logits'
			if reference_backend() == .opencl {
				actual_score := frame.scores.filter(it.id == actual)[0].logit
				assert frame.scores[0].logit - actual_score <= 0.5
				assert logits[actual] - logits[frame.next] <= 0.5
			}
			eprintln('${name} frame ${i}: expected ${frame.next}, got ${actual}; V logits ${logits[frame.next]} and ${logits[actual]}')
		}
		for score in frame.scores {
			delta := f32(math.abs(logits[score.id] - score.logit))
			max_error = math.max(max_error, delta)
			if logit_budget == none {
				assert delta <= 0.001 + 0.001 * math.abs(score.logit), '${name} frame ${i} token ${score.id}'
			}
		}
		if i + 1 < spec.frames.len {
			logits = context.decode([frame.next])!
		}
	}
	if limit := logit_budget {
		eprintln('${name}: max logit error ${max_error}, ${spec.frames.len - mismatches}/${spec.frames.len} greedy IDs matched')
		assert max_error <= limit, '${name}: max logit error ${max_error} exceeds ${limit}'
	}
	assert mismatches <= greedy_budget
	return first_logits
}

fn test_stories_matches_pinned_llama_cpp() ! {
	compare_reference('stories', os.join_path(@VMODROOT, 'models'), none)!
}

fn test_text_decoder_layouts_match_pinned_llama_cpp() ! {
	models := os.join_path(@VMODROOT, 'tests', 'reference', 'text-models')
	compare_reference(os.join_path('text-models', 'qwen35moe'), models, none)!
	for architecture in grouped_attention_architectures {
		compare_reference(os.join_path('text-models', architecture), models, none)!
	}
	for architecture in classic_decoder_architectures {
		compare_reference(os.join_path('text-models', architecture), models, none)!
	}
}

fn test_ernie45_published_model_matches_pinned_llama_cpp() ! {
	models := os.getenv('LLAMA_V_ERNIE45_MODELS')
	if models != '' {
		compare_reference('ernie4_5-0.3b', models, f32(0.45))!
	}
}

fn test_pythia14m_published_model_matches_pinned_llama_cpp() ! {
	models := os.getenv('LLAMA_V_PYTHIA_MODELS')
	if models != '' {
		compare_reference('pythia-14m', models, f32(1.5))!
	}
}

fn test_extended_llama_cpp_reference() ! {
	if os.getenv('LLAMA_V_EXTENDED_PARITY') == '1' {
		models := os.join_path(@VMODROOT, 'models')
		compare_reference('qwen35', models, f32(1.25))!
		compare_reference('moe', models, f32(0.15))!
	}
}

fn test_qwen3_asr_text_decoder_matches_pinned_reference() ! {
	models := os.getenv('LLAMA_V_ASR_MODELS')
	if models != '' {
		compare_reference('qwen3-asr-text', models, f32(0.65))!
	}
}

fn test_llama32_reference() ! {
	if os.getenv('LLAMA_V_LLAMA32_PARITY') == '1' {
		compare_reference('llama32', os.join_path(@VMODROOT, 'models'), f32(0.3))!
	}
}

fn test_lfm2_reference() ! {
	if os.getenv('LLAMA_V_LFM2_PARITY') == '1' {
		compare_reference('lfm2', os.join_path(@VMODROOT, 'models'), f32(0.35))!
	}
}

fn test_gpt2_reference() ! {
	if os.getenv('LLAMA_V_GPT2_PARITY') == '1' {
		greedy_budget := if reference_backend() == .opencl { 1 } else { 0 }
		compare_reference_with_greedy_budget('gpt2', os.join_path(@VMODROOT, 'models'), f32(1.25),
			greedy_budget)!
	}
}

fn test_phi3_mini_reference() ! {
	models := os.getenv('LLAMA_V_PHI3_MODELS')
	if models != '' {
		limit := match reference_backend() {
			.vulkan { f32(1.0) }
			.metal { f32(2.4) }
			.opencl { f32(1.3) }
			else { f32(1.5) }
		}
		compare_reference('phi3-mini', models, limit)!
	}
}

fn test_phi3_mini_longrope_reference() ! {
	models := os.getenv('LLAMA_V_PHI3_LONG_MODELS')
	if models != '' {
		short := compare_reference_with_greedy_budget('phi3-mini-128k-short', models, f32(1.2), 0)!
		long := compare_reference_with_greedy_budget('phi3-mini-128k-long', models, f32(0.85), 0,
			max_cache_bytes: u64(3200) * 1024 * 1024
		)!
		// France is on both reference score lists and has a measurable mode delta.
		assert long[3444] - short[3444] > 0.5
	}
}

fn test_gemma_2b_reference() ! {
	models := os.getenv('LLAMA_V_GEMMA_MODELS')
	if models != '' {
		compare_reference('gemma-2b-it', models, f32(1.0))!
	}
}

fn test_gemma2_2b_reference() ! {
	models := os.getenv('LLAMA_V_GEMMA2_MODELS')
	if models != '' {
		full := compare_reference_with_greedy_budget('gemma2-2b', models, f32(1.0), 0)!
		local := compare_reference_with_greedy_budget('gemma2-2b-swa8', models, f32(1.0), 0)!
		// Token 688 is among the top scores with both windows.
		assert local[688] - full[688] > 2
	}
}

fn test_gemma3_270m_reference() ! {
	if os.getenv('LLAMA_V_GEMMA3_PARITY') == '1' {
		limit := match reference_backend() {
			.metal { f32(2.0) }
			.vulkan { f32(2.4) }
			else { f32(1.5) }
		}
		compare_reference('gemma3-270m', os.join_path(@VMODROOT, 'models'), limit)!
	}
	if os.getenv('LLAMA_V_GEMMA3_LONG_PARITY') == '1' {
		limit := if reference_backend() == .vulkan { f32(1.6) } else { f32(1.5) }
		compare_reference('gemma3-270m-swa', os.join_path(@VMODROOT, 'models'), limit)!
	}
}

fn test_gemma4_e2b_reference() ! {
	models := os.getenv('LLAMA_V_GEMMA4_MODELS')
	if models != '' {
		compare_reference('gemma4-e2b', models, f32(0.60))!
	}
	if long_models := os.getenv_opt('LLAMA_V_GEMMA4_LONG_MODELS') {
		if long_models != '' {
			compare_reference('gemma4-e2b-swa', long_models, f32(0.60))!
		}
	}
}

fn test_gemma4_cache_edits_match_pinned_reference() ! {
	models := os.getenv('LLAMA_V_GEMMA4_CACHE_MODELS')
	if models != '' {
		compare_cache_reference('cache-gemma4', models, 0.60, 0)!
		compare_cache_reference('cache-gemma4', models, 0.60, 64)!
	}
}

fn test_gemma4_moe_matches_pinned_reference() ! {
	models := os.getenv('LLAMA_V_GEMMA4_MOE_MODELS')
	if models != '' {
		compare_reference('gemma4-moe-tiny', models, f32(0.04))!
	}
	full := os.getenv('LLAMA_V_GEMMA4_MOE_26B_MODELS')
	if full != '' {
		compare_reference('gemma4-moe-26b', full, f32(4.0))!
	}
}

// Opt-in replay of the full public weights. The regular CI uses the small
// synthetic MoE fixture and verifies the 35B placement from tensor metadata.
fn test_qwen35_moe_35b_reference() ! {
	models := os.getenv('LLAMA_V_QWEN35_MOE_35B_MODELS')
	if models == '' { return }
	mut options := ModelOptions{ max_cache_bytes: u64(256) << 20 }
	if host := os.getenv_opt('LLAMA_V_TEST_HOST_KV_TYPE') {
		options.host_kv_type = parse_host_kv_type(host)!
		if options.host_kv_type != .fp32 { options.max_cache_bytes = cache_byte_limit }
	}
	if reference_backend() != .cpu {
		options.n_gpu_layers = -1
		options.dynamic_experts = true
		options.gpu_attention = true
		if device := os.getenv_opt('LLAMA_V_TEST_GPU_KV_TYPE') {
			options.gpu_kv_type = parse_gpu_kv_type(device)!
		} else if options.host_kv_type == .fp32 {
			options.gpu_kv_type = GpuKvType.q8_0
		}
		options.max_gpu_weight_bytes = u64(2048) << 20
	}
	compare_reference_with_greedy_budget('qwen35moe-35b', models, f32(2.0), 0, options)!
}

fn test_low_bit_k_model_reference() ! {
	if os.getenv('LLAMA_V_K_QUANT_PARITY') == '1' {
		models := os.join_path(@VMODROOT, 'models')
		compare_reference('gpt2-q2-k', models, f32(0.01))!
		// The Q3_K_S fixture has near-tied greedy selections.
		greedy_budget := match reference_backend() {
			.cpu { 1 }
			.metal, .opencl { 2 }
			else { 0 }
		}
		compare_reference_with_greedy_budget('gpt2-q3-k', models, f32(1.1), greedy_budget)!
	}
}

fn test_smollm_iq4_reference() ! {
	if os.getenv('LLAMA_V_IQ4_PARITY') == '1' {
		// The F32-input GPU kernels still differ at one near-tied selection.
		greedy_budget := if reference_backend() == .cpu { 0 } else { 1 }
		limit := if reference_backend() == .opencl { f32(0.9) } else { f32(0.75) }
		compare_reference_with_greedy_budget('smollm-iq4-xs', os.join_path(@VMODROOT, 'models'),
			limit, greedy_budget)!
	}
}
