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
	allocations int
	closes      int
	calls       map[string]int
}

fn (device &RecordingDevice) device_memory() !DeviceMemory {
	return DeviceMemory{ backend: .cuda, total: model_byte_limit, available: model_byte_limit }
}

fn (mut device RecordingDevice) prepare(plan &OffloadPlan, matrices []&WeightMatrix) ! {
	for weight in matrices {
		if weight.name in plan.tensors {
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
	return cpu.project(weight, input, options)
}

fn (mut device RecordingDevice) close() {
	device.allocations = 0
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
		for count in [2, 5, -1] {
			verify_device_logits(backend, count)!
		}
		if os.getenv('LLAMA_V_TEST_OFFLOAD_Q4') == '1' {
			verify_quantized_offload(backend)!
		}
	}
}

fn verify_device_logits(backend Backend, count int) ! {
	mut reference := open_model(stories_path())!
	defer { reference.close() or { panic(err) } }
	mut model := open_model(stories_path(),
		backend:              backend
		n_gpu_layers:         count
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

fn verify_quantized_offload(backend Backend) ! {
	path := os.join_path(@VMODROOT, 'models', 'stories15M-q4_0.gguf')
	mut model := open_model(path,
		backend:              backend
		n_gpu_layers:         -1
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
