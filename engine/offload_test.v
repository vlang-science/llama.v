module engine

import math
import os

fn test_offload_input_cache_detects_mutations_and_interrupted_copies() {
	mut snapshot := UploadedInput{}
	mut input := [u8(0), 1, 2, 3]
	first := snapshot.needs_upload(input)
	assert first
	snapshot.remember(input)
	reuse := snapshot.needs_upload(input.clone())
	assert !reuse
	input[0] = 8
	changed := snapshot.needs_upload(input)
	assert changed
	// The failed upload did not call remember. Retry even the previous bytes.
	input[0] = 0
	retry := snapshot.needs_upload(input)
	assert retry
}

fn test_offload_budget_counts_packed_experts_and_reusable_buffers() ! {
	// A 40-block model with mixed dense/packed weights, a tied head and eight experts.
	mut tensors := map[string]TensorInfo{}
	for i in 0 .. 40 {
		tensors['blk.${i}.attn_q.weight'] = TensorInfo{ shape: [32, 2], kind: .fp16, count: 64, size: 128 }
		tensors['blk.${i}.ffn_up_exps.weight'] = TensorInfo{ shape: [32, 2, 8], kind: .q4_0, count: 512, size: 288 }
	}
	tensors['token_embd.weight'] = TensorInfo{ shape: [32, 1000], kind: .fp32, count: 32000, size: 128000 }
	g := Gguf{ tensors: tensors }
	block := u64(256 + 288)
	layout := new_offload_layout(&g, 40, -1, max_gpu_weight_bytes: 24 * block)!
	memory := DeviceMemory{ backend: .cuda, total: 1000000, available: 500000 }
	plan := layout.fit(memory, -1, true)!
	assert plan.gpu_layers == 24 && plan.gpu_bytes == 24 * block
	assert plan.workspace_bytes() == 4 * (32 + 2)
	assert 'blk.15.attn_q.weight' !in plan.tensors && 'blk.16.attn_q.weight' in plan.tensors
	assert 'blk.39.ffn_up_exps.weight' in plan.tensors && 'token_embd.weight' !in plan.tensors
	assert layout.total == 40 * block + 128000
	experts := new_offload_layout(&g, 40, -1, max_gpu_weight_bytes: 24 * block, cpu_moe: true)!
	host := experts.fit(memory, -1, true)!
	assert host.gpu_layers == 40 && host.gpu_bytes == 40 * 256
	assert 'blk.39.ffn_up_exps.weight' !in host.tensors && 'token_embd.weight' !in host.tensors
	assert experts.total == layout.total
	assert layout.fit(DeviceMemory{ ...memory, available: block + 100 }, -1, true)!.gpu_layers == 0
	assert layout.fit(DeviceMemory{ ...memory, available: block + 200 }, -1, true)!.gpu_layers == 1
	fixed := new_offload_layout(&g, 40, 24, ModelOptions{})!
	fixed.fit(DeviceMemory{ ...memory, available: 0 }, 24, true) or {
		assert err.msg().contains('--n-gpu-layers 24')
		return
	}
	assert false, 'an explicit count was silently reduced'
}

fn test_large_output_head_stays_on_cpu_when_blocks_fit() ! {
	g := Gguf{
		tensors: {
			'blk.0.attn_q.weight': TensorInfo{ shape: [4096, 4096], kind: .fp32, count: 16777216, size: 67108864 }
			'output.weight':       TensorInfo{ shape: [4096, 248320], kind: .fp16, count: 1017118720, size: 2034237440 }
		}
	}
	layout := new_offload_layout(&g, 1, -1, ModelOptions{})!
	memory := DeviceMemory{ backend: .cuda, total: u64(8) << 30, available: u64(3) << 30 }
	plan := layout.fit(memory, -1, true)!
	assert plan.gpu_layers == 1 && plan.gpu_bytes == 67108864
	assert 'output.weight' !in plan.tensors
	assert layout.total - plan.gpu_bytes == 4068474880
	full := layout.fit(DeviceMemory{ ...memory, available: memory.total }, -1, true)!
	assert 'output.weight' in full.tensors && full.gpu_bytes == layout.total
}

@[heap]
struct RecordingDevice {
	fail bool
mut:
	uploads     int
	fail_at     int
	contents    map[u64]&WeightMatrix
	allocations int
	closes      int
	calls       map[string]int
}

fn (device &RecordingDevice) device_memory() !DeviceMemory {
	return DeviceMemory{ backend: .cuda, total: model_byte_limit, available: model_byte_limit }
}

fn (mut device RecordingDevice) prepare(plan &OffloadPlan, matrices []&WeightMatrix) ! {
	for weight in matrices {
		if plan.uses_gpu(weight) {
			device.allocations++
			if device.fail {
				return error('CUDA allocate device bytes: CUDA_ERROR_OUT_OF_MEMORY')
			}
		}
	}
}

fn (mut device RecordingDevice) project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	device.calls[weight.name]++
	mut cpu := CpuProjector{}
	stored := device.contents[u64(voidptr(weight))] or { weight }
	return cpu.project(stored, input, options)
}

fn (mut device RecordingDevice) overwrite_expert(slot &WeightMatrix, data []u8) ! {
	device.uploads++
	if device.uploads == device.fail_at { return error('interrupted upload') }
	kind := if slot.kind.is_quantized() { slot.kind } else { WeightKind.fp32 }
	device.contents[u64(voidptr(slot))] = matrix_from_weights(data.clone(), kind, slot.rows, slot.cols)
}

fn (mut device RecordingDevice) run_attention(_ &AttentionCall) ![]f32 {
	return error('unexpected device attention')
}

fn (mut device RecordingDevice) close() {
	device.allocations = 0
	device.contents.clear()
	device.closes++
}

fn stories_path() string {
	return os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
}

fn test_partial_device_allocation_is_released_and_only_auto_can_retry() ! {
	for requested in [1, -1] {
		mut device := &RecordingDevice{ fail: true }
		mut layout := &OffloadLayout{
			requested: requested
			matrices:  [&WeightMatrix{ name: 'blk.1.attn_q.weight' }]
			pending:   &PendingOffload{
				device: device
				plan:   OffloadPlan{
					gpu_layers: 1
					tensors:    {
						'blk.1.attn_q.weight': true
					}
				}
			}
		}
		projector, plan := layout.acquire() or {
			assert requested == 1 && err.msg().contains('CUDA_ERROR_OUT_OF_MEMORY')
			assert device.allocations == 0 && device.closes == 1
			continue
		}
		assert requested == -1 && plan.gpu_layers == 0 && projector is CpuProjector
		assert device.allocations == 0 && device.closes == 1
	}
}

fn test_offload_dispatch_preserves_prefill_decode_and_kv_cache() ! {
	mut model := open_model(stories_path(), backend: .cuda, n_gpu_layers: 0)!
	defer { model.close() or { panic(err) } }
	mut cpu := model.new_context(24)!
	defer { cpu.close() }
	assert cpu.backend.projector is CpuProjector
	mut device := &RecordingDevice{}
	mut layout := model.offload
	layout.pending = &PendingOffload{ device: device, plan: layout.fit(device.device_memory()!, 2, true)! }
	mut hybrid := model.new_context(24)!
	prompt := model.tokenize('Once upon a time', 24)!
	mut logits := cpu.decode(prompt)!
	first := hybrid.decode(prompt)!
	assert first == logits
	uploads := device.allocations
	assert uploads > 0 && device.calls.len == uploads
	for name, calls in device.calls {
		assert name.starts_with('blk.3.') || name.starts_with('blk.4.')
		assert calls == prompt.len
	}
	for _ in 0 .. 6 {
		token := sample(mut logits, 0)!
		logits = cpu.decode([token])!
		step := hybrid.decode([token])!
		assert step == logits
	}
	assert cpu.cache.keys == hybrid.cache.keys && cpu.cache.values == hybrid.cache.values
	assert device.allocations == uploads
	hybrid.reset()!
	replayed := hybrid.decode(prompt)!
	assert replayed == first
	hybrid.close()
	hybrid.close()
	assert device.closes == 1 && device.allocations == 0
}

fn test_offload_hardware_logits_and_context_reuse() ! {
	for backend in [Backend.vulkan, .cuda, .metal, .opencl] {
		if os.getenv('LLAMA_V_TEST_' + backend.str().to_upper()) != '1' {
			continue
		}
		verify_expert_attention(backend)!
		verify_dynamic_decode(backend)!
		verify_dynamic_fused(new_projector(backend)!)!
		verify_wide_attention(backend, .fp32, 256)!
		for kind in [GpuKvType.fp16, .q8_0] {
			verify_wide_attention(backend, kind, 256)!
			verify_wide_attention(backend, kind, 35)!
			verify_compact_snapshot(backend, kind, false)!
			verify_compact_snapshot(backend, kind, true)!
		}
		for count in [2, 5, -1] {
			verify_device_logits(backend, count, false)!
			verify_device_logits(backend, count, true)!
		}
		if os.getenv('LLAMA_V_TEST_OFFLOAD_Q4') == '1' {
			verify_quantized_offload(backend, false)!
			verify_quantized_offload(backend, true)!
		}
	}
}

fn verify_device_logits(backend Backend, count int, gpu_attention bool) ! {
	mut reference := open_model(stories_path())!
	defer { reference.close() or { panic(err) } }
	mut model := open_model(stories_path(),
		backend:              backend
		n_gpu_layers:         count
		gpu_attention:        gpu_attention
		max_gpu_weight_bytes: if count == -1 { u64(400000) } else { model_byte_limit }
	)!
	defer { model.close() or { panic(err) } }
	prompt := reference.tokenize('Once upon a time', 24)!
	mut cpu := reference.new_context(24)!
	defer { cpu.close() }
	for _ in 0 .. 2 {
		cpu.reset()!
		mut session := model.new_context(24)!
		plan := session.backend.plan or { return error('missing device plan') }
		assert plan.gpu_layers == if count == -1 { 2 } else { count }
		assert plan.memory.backend == backend && plan.memory.total > 0
		mut expected := cpu.decode(prompt)!
		mut actual := session.decode(prompt)!
		if gpu_attention {
			assert session.backend.gpu_rows.len == plan.gpu_layers
			assert plan.attention.kv_bytes > 0
		} else {
			assert session.backend.gpu_rows.len == 0
		}
		for _ in 0 .. 6 {
			assert actual.len == expected.len
			for i, value in actual {
				assert math.abs(value - expected[i]) < 0.001 + 0.001 * math.abs(expected[i])
			}
			next := sample(mut expected, 0)!
			chosen := sample(mut actual, 0)!
			assert chosen == next
			actual = session.decode([next])!
			expected = cpu.decode([next])!
		}
		session.close()
	}
}

fn verify_quantized_offload(backend Backend, gpu_attention bool) ! {
	path := os.join_path(@VMODROOT, 'models', 'stories15M-q4_0.gguf')
	mut model := open_model(path,
		backend:              backend
		n_gpu_layers:         -1
		gpu_attention:        gpu_attention
		max_gpu_weight_bytes: 2 * 1024 * 1024
	)!
	defer { model.close() or { panic(err) } }
	mut session := model.new_context(32)!
	defer { session.close() }
	plan := session.backend.plan or { return error('missing offload plan') }
	assert plan.gpu_layers == 3 && plan.has_packed
	assert plan.gpu_bytes <= 2 * 1024 * 1024
	assert 'token_embd.weight' !in plan.tensors
	mut cpu_model := open_model(path)!
	defer { cpu_model.close() or { panic(err) } }
	mut cpu := cpu_model.new_context(32)!
	defer { cpu.close() }
	mut tokens := model.tokenize('Once upon a time', 32)!
	for _ in 0 .. 8 {
		mut expected := cpu.decode(tokens)!
		mut actual := session.decode(tokens)!
		for i, value in actual {
			assert math.abs(value - expected[i]) < 0.01
		}
		next := sample(mut expected, 0)!
		chosen := sample(mut actual, 0)!
		assert chosen == next
		tokens = [next]
	}
}

fn expert_fixture() string {
	return os.join_path(@VMODROOT, 'tests', 'reference', 'text-models', 'qwen35moe.gguf')
}

fn test_expert_ids_select_complete_gate_up_down_sets() ! {
	g, mut mappings := read_model_files(expert_fixture(), model_byte_limit)!
	defer { close_mappings(mut mappings) }
	c := read_config(&g, 'qwen35moe')!
	assert c.experts_used == 2 && c.expert_count == 4 && c.shared_hidden == 24
	device := DeviceMemory{ backend: .cuda, available: 1 << 24 }
	mut layout := new_offload_layout(&g, c.layers, 2, gpu_experts: [1, 3])!
	layout.configure_attention(c, true)!
	layout.positions = 32
	fixed := layout.fit(device, 2, true)!
	assert fixed.experts.len == 2 && fixed.attention.buffers.len == 1
	assert fixed.attention.kv_bytes == 32 * 2 * 16 * 4
	for id in 0 .. 4 {
		for name in ['gate', 'up', 'down'] {
			weight := &WeightMatrix{ name: 'blk.3.ffn_${name}_exps.weight', expert: id }
			assert fixed.uses_gpu(weight) == (id in [1, 3])
		}
	}
	assert fixed.uses_gpu(&WeightMatrix{ name: 'blk.3.ffn_up_shexp.weight' })
	assert !fixed.uses_gpu(&WeightMatrix{ name: 'blk.0.ffn_up_exps.weight', expert: 1 })
	auto := new_offload_layout(&g, c.layers, 2,
		gpu_experts:          []int{}
		max_gpu_weight_bytes: fixed.gpu_bytes
	)!
	selected := auto.fit(device, 2, true)!
	assert selected.gpu_bytes == fixed.gpu_bytes && selected.experts.keys().sorted() == [
		0,
		1,
	]
	for ids in [[4], [-1], [1, 1]] {
		new_offload_layout(&g, c.layers, 2, gpu_experts: ids) or { continue }
		assert false, 'invalid expert selection'
	}
	// This would fit without the KV reservation.
	free := (fixed.gpu_bytes + fixed.workspace_bytes()) * 20 / 19 + 1
	layout.fit(DeviceMemory{ ...device, available: free }, 2, true) or {
		assert err.msg().contains('buffer bytes')
		return
	}
	assert false, 'KV memory was not reserved'
}

fn verify_expert_attention(backend Backend) ! {
	mut reference := open_model(expert_fixture())!
	defer { reference.close() or { panic(err) } }
	mut cpu := reference.new_context(32)!
	defer { cpu.close() }
	mut model := open_model(expert_fixture(),
		backend:       backend
		n_gpu_layers:  4
		gpu_experts:   [1, 3]
		gpu_attention: true
	)!
	defer { model.close() or { panic(err) } }
	mut session := model.new_context(32)!
	defer { session.close() }
	prompt := reference.tokenize('ab cab', 32)!
	mut actual := session.decode(prompt)!
	mut expected := cpu.decode(prompt)!
	snapshot := session.save_state()!
	assert session.backend.gpu_rows['blk.3.attn_output.weight'] == prompt.len
	for id in [17, 1, 17, 1, 0] {
		for j, value in actual {
			assert math.abs(value - expected[j]) < 0.001
		}
		chosen := sample(mut actual, 0)!
		assert chosen == id
		actual = session.decode([id])!
		expected = cpu.decode([id])!
	}
	session.reset()!
	session.decode([1, 2, 3, 4, 5])!
	session.restore_state(snapshot)!
	assert session.backend.gpu_rows.len == 0
	replay := session.decode([17])!
	cpu.reset()!
	cpu.decode(prompt)!
	baseline := cpu.decode([17])!
	for j, value in replay {
		assert math.abs(value - baseline[j]) < 0.001
	}
}

// Shapes and storage types from the 35B-A3B Q4_K_M header. This allocates
// metadata only, so CI exercises an 8 GiB device without a large download.
fn qwen35_test_tensor(kind WeightKind, dimensions ...int) TensorInfo {
	mut elements := u64(1)
	for dimension in dimensions { elements *= u64(dimension) }
	return TensorInfo{ shape: dimensions.clone(), kind: kind, count: elements, size: elements / u64(kind.block_elements()) * u64(kind.block_bytes()) }
}

fn test_35b_moe_on_an_eight_gib_device() ! {
	mut tensors := map[string]TensorInfo{}
	tensors['token_embd.weight'] = qwen35_test_tensor(.q8_0, 2048, 248320)
	tensors['output.weight'] = qwen35_test_tensor(.q6_k, 2048, 248320)
	tensors['output_norm.weight'] = qwen35_test_tensor(.fp32, 2048)
	c := Config{ layers: 40, heads: 16, kv_heads: 2, head_size: 256, q_size: 4096, kv_size: 512, delta: DeltaConfig{ interval: 4 } }
	for i in 0 .. c.layers {
		p := 'blk.${i}.'
		for name in ['attn_norm', 'post_attention_norm', 'ffn_gate_inp_shexp'] {
			tensors[p + name + '.weight'] = qwen35_test_tensor(.fp32, 2048)
		}
		tensors[p + 'ffn_gate_inp.weight'] = qwen35_test_tensor(.fp32, 2048, 256)
		for name in ['ffn_up', 'ffn_gate'] {
			tensors[p + name + '_exps.weight'] = qwen35_test_tensor(.q4_k, 2048, 512, 256)
			tensors[p + name + '_shexp.weight'] = qwen35_test_tensor(.q8_0, 2048, 512)
		}
		tensors[p + 'ffn_down_exps.weight'] = qwen35_test_tensor(.q5_k, 512, 2048, 256)
		tensors[p + 'ffn_down_shexp.weight'] = qwen35_test_tensor(.q8_0, 512, 2048)
		if c.delta.recurrent(i) {
			tensors[p + 'attn_gate.weight'] = qwen35_test_tensor(.q8_0, 2048, 4096)
			tensors[p + 'attn_qkv.weight'] = qwen35_test_tensor(.q8_0, 2048, 8192)
			tensors[p + 'ssm_out.weight'] = qwen35_test_tensor(.q8_0, 4096, 2048)
			for name in ['ssm_alpha.weight', 'ssm_beta.weight'] {
				tensors[p + name] = qwen35_test_tensor(.q8_0, 2048, 32)
			}
			tensors[p + 'ssm_conv1d.weight'] = qwen35_test_tensor(.fp32, 4, 8192)
			tensors[p + 'ssm_norm.weight'] = qwen35_test_tensor(.fp32, 128)
			for name in ['ssm_dt.bias', 'ssm_a'] {
				tensors[p + name] = qwen35_test_tensor(.fp32, 32)
			}
		} else {
			tensors[p + 'attn_k_norm.weight'] = qwen35_test_tensor(.fp32, 256)
			tensors[p + 'attn_q_norm.weight'] = qwen35_test_tensor(.fp32, 256)
			tensors[p + 'attn_output.weight'] = qwen35_test_tensor(.q8_0, 4096, 2048)
			tensors[p + 'attn_q.weight'] = qwen35_test_tensor(.q8_0, 2048, 8192)
			for name in ['attn_k.weight', 'attn_v.weight'] {
				tensors[p + name] = qwen35_test_tensor(.q8_0, 2048, 512)
			}
		}
	}
	assert tensors.len == 733
	g := Gguf{ tensors: tensors }
	mut layout := new_offload_layout(&g, 40, -1,
		gpu_experts:          []int{}
		max_gpu_weight_bytes: u64(6) << 30
	)!
	assert layout.total == u64(22005033472)
	layout.configure_attention(c, true)!
	layout.positions = 2048
	memory := DeviceMemory{ backend: .cuda, total: u64(8) << 30, available: u64(7) << 30 }
	plan := layout.fit(memory, -1, true)!
	assert plan.gpu_layers == 40 && plan.experts.len == 58
	mut adaptive := new_offload_layout(&g, 40, -1,
		dynamic_experts:      true
		max_gpu_weight_bytes: u64(6) << 30
	)!
	adaptive.configure_attention(c, true)!
	adaptive.positions = 2048
	initial := adaptive.fit(memory, -1, true)!
	assert initial.experts == plan.experts && initial.gpu_bytes == plan.gpu_bytes
	assert initial.allocations == plan.allocations && initial.attention.total_bytes() == plan.attention.total_bytes()
	assert plan.gpu_bytes == u64(1998151680) + 58 * u64(76021760)
	assert plan.attention.kv_bytes == u64(80) << 20 && plan.attention.buffers.len == 10
	assert plan.gpu_bytes + plan.workspace_bytes() + plan.attention.total_bytes() < memory.available
	for kind in [GpuKvType.fp16, .q8_0] {
		mut compact := new_offload_layout(&g, 40, -1,
			dynamic_experts:      true
			gpu_attention:        true
			gpu_kv_type:          kind
			max_gpu_weight_bytes: u64(6) << 30
		)!
		compact.configure_attention(c, true)!
		compact.positions = 2048
		short := compact.fit(memory, -1, true)!
		assert short.attention.kv_type == kind
		assert short.experts.len == 58 && short.gpu_bytes == plan.gpu_bytes
		expected_bytes := if kind == .fp16 { u64(40) << 20 } else { u64(21760) << 10 }
		assert short.attention.kv_bytes == expected_bytes
		compact.positions = 32768
		long := compact.fit(memory, -1, true)!
		assert long.attention.kv_bytes == 16 * expected_bytes
		assert long.gpu_layers == 40 && long.experts.len == 58
	}
	layout.positions = 32768
	f32_long := layout.fit(memory, -1, true)!
	assert f32_long.attention.kv_bytes == u64(1280) << 20 && f32_long.experts.len == 49
	layout.positions = 2048
	tight := layout.fit(DeviceMemory{ ...memory, available: u64(3) << 30 }, -1, true)!
	assert tight.gpu_layers == 40 && tight.experts.len < plan.experts.len
	layout.positions = 8192
	longer := layout.fit(DeviceMemory{ ...memory, available: u64(3) << 30 }, -1, true)!
	assert longer.experts.len < tight.experts.len
}

// Exercise the 35B-A3B head dimensions with nonzero inputs. The final row
// also checks masking, scaling and a stable softmax on high magnitude scores.
fn verify_wide_attention(backend Backend, kind GpuKvType, width int) ! {
	c := Config{ heads: 16, kv_heads: 2, head_size: width, q_size: 16 * width, kv_size: 2 * width }
	name := 'blk.3.attn_output.weight'
	mut device := new_projector(backend)!
	defer { device.close() }
	mut plan := OffloadPlan{ memory: device.device_memory()!, attention: AttentionPlan{ kv_type: kind } }
	plan.attention.add(name, AttentionShape{ query: c.q_size, kv: c.kv_size, heads: c.heads }, 9, plan.memory)!
	device.prepare(&plan, [])!
	mut handle := ProjectorHandle{ projector: device }
	mut cache := KvCache{ keys: []f32{len: 9 * c.kv_size}, values: []f32{len: 9 * c.kv_size} }
	mut rounded := KvCache{ keys: cache.keys.clone(), values: cache.values.clone() }
	for position in 0 .. 9 {
		for i in 0 .. c.kv_size {
			k := position * c.kv_size + i
			cache.keys[k] = math.sinf(f32(k) * 0.017)
			cache.values[k] = math.cosf(f32(k) * 0.053)
		}
		query := []f32{len: c.q_size, init: math.sinf(f32(index) * 0.009 + position) * if position == 8 {
			f32(50)
		} else {
			f32(1)
		}}
		window := if position > 4 { 3 } else { 0 }
		for head in 0 .. c.kv_heads {
			start := position * c.kv_size + head * width
			end := start + width
			copy(mut rounded.keys[start..end], reference_kv_head(kind, cache.keys[start..end])!)
			copy(mut rounded.values[start..end], reference_kv_head(kind, cache.values[start..end])!)
		}
		expected := attend_dense_cache(query, c, position, position + 1, 0, window, &rounded)
		actual := handle.device_attention(name, query, c, position, 0, window, &cache, &plan.attention)!
		for j, score in expected {
			assert math.abs(actual[j] - score) < 0.001
		}
	}
}

// Use the separate projection quantizer to check the packed GPU path.
fn reference_kv_head(kind GpuKvType, values []f32) ![]f32 {
	match kind {
		.fp32 { return values.clone() }
		.fp16 { return values.map(half_to_float(float_to_half(it))) }
		.q8_0 {
			mut padded := []f32{len: ((values.len + 31) / 32) * 32}
			copy(mut padded, values)
			q := quantize_q8_0_activations(padded) or { return error('invalid reference input') }
			return []f32{len: values.len, init: f32(q.quants[index]) * q.scales[index / 32]}
		}
	}
}

fn verify_compact_snapshot(backend Backend, kind GpuKvType, compact_host bool) ! {
	mut model := open_model(expert_fixture(),
		backend:       backend
		n_gpu_layers:  4
		gpu_attention: true
		gpu_kv_type:   if compact_host { none } else { ?GpuKvType(kind) }
		host_kv_type:  if compact_host { kind } else { GpuKvType.fp32 }
		gpu_experts:   [1, 3]
	)!
	defer { model.close() or { panic(err) } }
	mut session := model.new_context(32)!
	defer { session.close() }
	plan := session.backend.plan or { return error('missing offload plan') }
	assert plan.attention.kv_type == kind && plan.attention.buffers.len == 1
	prompt := model.tokenize('ab cab', 32)!
	mut logits := session.decode(prompt)!
	assert session.backend.gpu_rows['blk.3.attn_output.weight'] == prompt.len
	snapshot := session.save_state()!
	for id in [17, 1, 17, 1, 0] {
		chosen := sample(mut logits, 0)!
		assert chosen == id
		logits = session.decode([id])!
	}
	session.reset()!
	session.decode([1, 2, 3, 4, 5, 6, 7])!
	session.restore_state(snapshot)!
	replay := session.decode([17, 1, 17, 1, 0])!
	for j, value in replay {
		assert math.abs(value - logits[j]) < 0.0001
	}
}

// One slot and three fused experts. Each Q8_0 row has only one nonzero
// element, with both its bytes and the host-side scale depending on the ID.
fn fused_cache_weight(name string, rows int, id int) &WeightMatrix {
	mut packed := []u8{len: rows * q8_block_bytes}
	for row in 0 .. rows {
		base := row * q8_block_bytes
		packed[base + 1] = 0x38 // binary16 0.5
		packed[base + 2] = u8(id + 1)
	}
	return &WeightMatrix{
		name:   name
		expert: id
		kind:   .q8_0
		rows:   rows
		cols:   32
		packed: packed
		scales: [f32(id + 1) / 4]
	}
}

fn fused_cache_experts() []DenseFfn {
	return []DenseFfn{len: 3, init: DenseFfn{
		up:   fused_cache_weight('blk.0.ffn_gate_up_exps.weight', 64, index)
		down: fused_cache_weight('blk.0.ffn_down_exps.weight', 32, index)
	}}
}

fn fused_cache_handle(device ProjectionDevice, experts []DenseFfn) !&ProjectorHandle {
	mut plan := OffloadPlan{ memory: device.device_memory()!, gpu_layers: 1 }
	plan.experts[0] = true
	mut matrices := []&WeightMatrix{}
	for matrix in [experts[0].up, experts[0].down] {
		plan.add(ProjectionSize{
			name:           matrix.name
			rows:           matrix.rows
			cols:           matrix.cols
			kind:           matrix.kind
			experts:        3
			largest_buffer: u64(matrix.packed.len)
		})!
		matrices << matrix
	}
	mut handle := &ProjectorHandle{ projector: device, plan: plan, expert_cache: ExpertCache{ dynamic: true } }
	handle.projector.prepare(&plan, matrices)!
	return handle
}

fn verify_dynamic_fused(device ProjectionDevice) ! {
	ffn := MoeFfn{ experts: fused_cache_experts() }
	mut handle := fused_cache_handle(device, ffn.experts)!
	defer { handle.close() }
	mut cpu := ProjectorHandle{ projector: CpuProjector{} }
	input := []f32{len: 32, init: f32(1)}
	c := Config{ experts_used: 1, expert_scale: 1 }
	for step in 0 .. 84 {
		// Single misses never trigger a transfer. The hot expert shifts twice.
		id := if step == 0 {
			1
		} else if step < 36 {
			2
		} else {
			0
		}
		logits := []f32{len: 3, init: if index == id { f32(3) } else { f32(0) }}
		expected := ffn.project_experts(input, logits, c, mut cpu)!
		actual := ffn.project_experts(input, logits, c, mut handle)!
		for i, value in actual {
			assert math.abs(value - expected[i]) < 0.0001
		}
		if step < 3 {
			assert handle.expert_cache.stats.replacements == 0
		}
		if step == 3 {
			assert handle.expert_cache.stats.replacements == 1
		}
	}
	stats := handle.expert_cache.stats
	assert stats.replacements == 2 && stats.uploaded_bytes == 2 * 96 * q8_block_bytes
	assert stats.gpu_routes + stats.cpu_routes == 84 && stats.gpu_routes > 48
}

fn test_dynamic_fused_experts_reuse_slots_and_track_workload() ! {
	mut device := &RecordingDevice{}
	verify_dynamic_fused(device)!
	assert device.uploads == 4 && device.closes == 1 && device.allocations == 0
}

fn test_interrupted_expert_copy_never_exposes_partial_weights() ! {
	mut device := &RecordingDevice{ fail_at: 2 }
	experts := fused_cache_experts()
	mut handle := fused_cache_handle(device, experts)!
	defer { handle.close() }
	routes := [ExpertRoute{ id: 2 }]
	for _ in 0 .. 2 { handle.route_experts(experts, routes)! }
	handle.route_experts(experts, routes) or {
		assert err.msg().contains('interrupted upload')
		assert device.allocations == 2 && device.uploads == 2
		assert handle.expert_cache.stats.replacements == 0
		for expert in experts {
			assert handle.expert_cache.resident(expert.up) == none
			assert handle.expert_cache.resident(expert.down) == none
		}
		// Equivalent to the first FFN projection after resetting a failed context.
		mut cpu := ProjectorHandle{ projector: CpuProjector{} }
		x := []f32{len: 32, init: f32(1)}
		for id in [0, 2] {
			a := experts[id].project(x, mut handle)!
			b := experts[id].project(x, mut cpu)!
			assert a == b
		}
		return
	}
	assert false, 'injected failure was swallowed'
}

fn test_dynamic_zero_full_and_rate_limits() {
	experts := fused_cache_experts()
	for count in [0, 3] {
		mut pool := new_expert_pool(experts, count)
		for _ in 0 .. 50 {
			if _ := pool.observe([ExpertRoute{ id: 2 }]) {
				assert false, 'zero/full placement attempted to move an expert'
			}
		}
	}
	mut pool := new_expert_pool(experts, 1)
	for i in 1 .. 12 {
		if _ := pool.observe([ExpertRoute{ id: 1 }, ExpertRoute{ id: 2 }]) {
			assert i in [3, 7, 11]
		} else {
			assert i !in [3, 7, 11]
		}
	}
}

fn verify_dynamic_decode(backend Backend) ! {
	mut reference := open_model(expert_fixture(), n_gpu_layers: 0)!
	defer { reference.close() or { panic(err) } }
	mut cpu := reference.new_context(32)!
	defer { cpu.close() }
	mut device := &RecordingDevice{}
	baseline := reference.offload.candidate(device.device_memory()!, 4, true, [0])!
	mut model := if backend == .cpu {
		open_model(expert_fixture(), n_gpu_layers: 0)!
	} else {
		open_model(expert_fixture(),
			backend:              backend
			n_gpu_layers:         4
			dynamic_experts:      true
			gpu_attention:        true
			max_gpu_weight_bytes: baseline.gpu_bytes
		)!
	}
	defer { model.close() or { panic(err) } }
	if backend == .cpu {
		model.offload.pending = &PendingOffload{ device: device, plan: baseline }
	}
	mut session := model.new_context(32)!
	defer { session.close() }
	if backend == .cpu { session.backend.expert_cache = ExpertCache{ dynamic: true } }
	plan := session.backend.plan or { return error('missing placement') }
	assert plan.experts.len == 1 && plan.gpu_bytes == baseline.gpu_bytes
	allocations := device.allocations
	prompt := reference.tokenize('ab cab', 32)!
	mut inputs := prompt.clone()
	for i in 0 .. 13 {
		actual := session.decode(inputs)!
		expected := cpu.decode(inputs)!
		for j, value in actual {
			assert math.abs(value - expected[j]) < 0.001
		}
		inputs = [if i % 2 == 0 { 17 } else { 1 }]
	}
	stats := session.expert_stats()
	assert stats.gpu_routes + stats.cpu_routes == u64((prompt.len + 12) * 4 * 2)
	assert stats.gpu_routes > 0 && stats.cpu_routes > 0 && stats.replacements > 0
	assert stats.uploaded_bytes > 0 && session.backend.expert_cache.by_tensor.len == 12
	assert cpu.expert_stats().gpu_routes == 0 && cpu.expert_stats().cpu_routes == stats.gpu_routes + stats.cpu_routes
	snapshot := session.save_state()!
	expected := cpu.decode([17])!
	session.reset()!
	session.decode([2, 2, 2, 2, 2])!
	session.restore_state(snapshot)!
	actual := session.decode([17])!
	for j, value in actual {
		assert math.abs(value - expected[j]) < 0.001
	}
	if backend == .cpu {
		assert device.allocations == allocations && device.uploads == 3 * session.expert_stats().replacements
	}
}

fn test_dynamic_prefill_decode_and_restore() ! {
	verify_dynamic_decode(.cpu)!
}

fn test_dynamic_isolation_between_projectors_using_the_same_experts() ! {
	experts := fused_cache_experts()
	mut first := fused_cache_handle(&RecordingDevice{}, experts)!
	defer { first.close() }
	mut second := fused_cache_handle(&RecordingDevice{}, experts)!
	defer { second.close() }
	for _ in 0 .. 5 {
		first.route_experts(experts, [ExpertRoute{ id: 1 }])!
		second.route_experts(experts, [ExpertRoute{ id: 2 }])!
	}
	assert first.expert_cache.resident(experts[1].down)? == experts[0].down
	assert second.expert_cache.resident(experts[1].down) == none
	assert second.expert_cache.resident(experts[2].up)? == experts[0].up
	assert first.expert_cache.resident(experts[2].up) == none
	assert experts[0].down.packed[2] == 1
}

fn test_dynamic_rejects_ambiguous_or_inapplicable_settings() ! {
	g, mut mappings := read_model_files(expert_fixture(), model_byte_limit)!
	defer { close_mappings(mut mappings) }
	for options in [ModelOptions{ dynamic_experts: true, gpu_experts: [1] },
		ModelOptions{ dynamic_experts: true, cpu_moe: true }] {
		new_offload_layout(&g, 4, 1, options) or { continue }
		assert false, 'incompatible placement settings accepted'
	}
	new_offload_layout(&Gguf{}, 4, 1, dynamic_experts: true) or {
		assert err.msg().contains('MoE model')
		return
	}
	assert false, 'dynamic placement accepted for a dense model'
}

fn test_packed_host_attention_matches_rounded_f32_with_gqa() ! {
	for width in [35, 256] {
		c := Config{
			context:      8
			layers:       2
			heads:        8
			kv_heads:     2
			head_size:    width
			q_size:       8 * width
			kv_size:      2 * width
			alibi_slopes: alibi_slopes(8, 4)
		}
		base := c.kv_size * c.context
		query := []f32{len: c.q_size, init: f32(index % 23 - 11) / 17}
		for kind in [GpuKvType.fp16, .q8_0] {
			mut compact := new_cache(c, 8, cache_byte_limit, kv_type: kind)!
			mut rounded := new_cache(c, 8, cache_byte_limit)!
			assert compact.keys.len == 0 && compact.values.len == 0
			for position in 0 .. 8 {
				k := []f32{len: c.kv_size, init: f32((index * 5 + position) % 71 - 35) / 23}
				v := []f32{len: c.kv_size, init: f32((index * 7 + position) % 13 - 6) / 11}
				compact.write_kv(base, position, c, k, v)!
				for h in 0 .. 2 {
					start := h * width
					dst := base + position * c.kv_size + start
					copy(mut rounded.keys[dst..dst + width], reference_kv_head(kind, k[start..start + width])!)
					copy(mut rounded.values[dst..dst + width], reference_kv_head(kind, v[start..start + width])!)
				}
				for window in [0, 3] {
					expect := attend_dense_cache(query, c, position, position + 1, base, window, &rounded)
					got := attend_dense_cache(query, c, position, position + 1, base, window, &compact)
					assert got == expect
				}
			}
		}
	}
}

fn test_packed_host_cache_snapshot_replays_across_capacities() ! {
	for path in [stories_path(), expert_fixture()] {
		for kind in [GpuKvType.fp16, .q8_0] {
			verify_packed_host_snapshot(path, kind)!
		}
	}
}

fn verify_packed_host_snapshot(path string, kind GpuKvType) ! {
	mut model := open_model(path, host_kv_type: kind)!
	defer { model.close() or { panic(err) } }
	mut source := model.new_context(16, recurrent_rollback_slots: 2)!
	defer { source.close() }
	mut dest := model.new_context(32)!
	defer { dest.close() }
	tokens := [1, 2, 3, 4]
	first := source.decode(tokens)!
	_, recurrent := model.config.cache_elements()
	expected := u64(16 * model.config.host_kv_words(kind) + recurrent) * sizeof(u32)
	assert source.cache_bytes() == expected + model.config.rollback_bytes(2, 16)
	state := source.save_state()!
	assert state.len == source.snapshot_size(4, state_header_size, true)!
	next := source.decode([3, 1, 2])!
	dest.decode([4, 3, 2, 1, 2])!
	dest.restore_state(state)!
	assert dest.logits()! == first
	restored := dest.save_state()!
	assert restored == state
	replayed := dest.decode([3, 1, 2])!
	assert replayed == next
	dest.reset()!
	restarted := dest.decode(tokens)!
	assert restarted == first
	mut plain := open_model(path)!
	defer { plain.close() or { panic(err) } }
	mut f32_dest := plain.new_context(32)!
	defer { f32_dest.close() }
	f32_dest.restore_state(state) or {
		assert err.msg().contains('host KV type')
		assert f32_dest.position == 0
		return
	}
	assert false, 'different host KV layout accepted'
}
