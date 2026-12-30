module engine

import math
import os

fn test_packed_kv_keeps_heads_and_key_value_scales_independent() ! {
	// Two heads of 35 values exercise the short last block and a partial word.
	width := 35
	keys := []f32{len: width * 2, init: if index < width { f32(index - 16) } else { f32(0) }}
	values := []f32{len: width * 2, init: f32(21 - index) / 1024}
	for kind in [GpuKvType.fp32, .fp16, .q8_0] {
		words := kind.head_words(width)
		mut data := []u32{len: words * 2, init: u32(0xffffffff)}
		kind.pack_row(mut data, keys, values, width)!
		for head in 0 .. 2 {
			base := head * words
			for side, input in [keys, values] {
				row := input[head * width..(head + 1) * width]
				mut padded := []f32{len: 64}
				copy(mut padded, row)
				reference := quantize_q8_0_activations(padded) or { return error('invalid test input') }
				for i, value in row {
					match kind {
						.fp32 {
							assert data[base + side * width + i] == math.f32_bits(value)
						}
						.fp16 {
							assert u16(data[base + i] >> (side * 16)) == float_to_half(value)
						}
						.q8_0 {
							scale := u16(data[base + i / 32] >> (side * 16))
							assert half_to_float(scale) == reference.scales[i / 32]
							code := data[base + 2 + side * 9 + i / 4] >> (8 * (i % 4))
							assert i8(code) == reference.quants[i]
						}
					}
				}
			}
		}
	}
}

fn test_compact_kv_rejects_unrepresentable_input() {
	for kind in [GpuKvType.fp16, .q8_0] {
		for bad in [f32(math.inf(1)), f32(math.nan()), f32(1e12)] {
			mut data := []u32{len: kind.head_words(16)}
			kind.pack_row(mut data, []f32{len: 16, init: bad}, []f32{len: 16}, 16) or { continue }
			assert false, 'invalid or overflowing KV input accepted'
		}
	}
}

fn test_kv_buffer_limit_applies_after_packing() ! {
	shape := AttentionShape{ query: 4096, kv: 512, heads: 16 }
	// A 64K context needs 256 MiB per F32 layer. Only the compact
	// layouts fit the 128 MiB storage buffer limit used for Vulkan.
	memory := DeviceMemory{ backend: .vulkan }
	for kind in [GpuKvType.fp32, .fp16, .q8_0] {
		mut plan := AttentionPlan{ kv_type: kind }
		plan.add('layer', shape, 65536, memory) or {
			assert kind == .fp32 && err.msg().contains('GPU KV buffer')
			assert plan.buffers.len == 0 && plan.kv_bytes == 0
			continue
		}
		assert kind != .fp32
		mib := if kind == .fp16 { 128 } else { 68 }
		assert plan.kv_bytes == u64(mib) << 20
		assert plan.buffers['layer'] == (mib << 18)
		assert plan.input_size == attention_header + 16 + 4096 + 2 * kind.head_words(256)
	}
}

fn test_kv_type_requires_device_attention_in_api() {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	open_model(path, n_gpu_layers: 0, gpu_kv_type: .fp16) or {
		assert err.msg().contains('--gpu-attention')
		return
	}
	assert false, 'compact GPU cache requested without GPU attention'
}

@[heap]
struct KvUploadProbe {
	CpuProjector
mut:
	input   []u32
	restore []u32
}

fn (mut device KvUploadProbe) run_attention(call &AttentionCall) ![]f32 {
	device.input = call.input.clone()
	device.restore = call.restore.clone()
	return []f32{len: call.output_size}
}

fn test_kv_upload_sends_history_only_after_a_gap() ! {
	c := Config{ heads: 1, kv_heads: 1, head_size: 4, q_size: 4, kv_size: 4 }
	query := []f32{len: 4}
	// A nonzero layer offset and four distinct rows catch prefix misalignment.
	cache := KvCache{ keys: []f32{len: 20, init: f32(index)}, values: []f32{len: 20, init: -f32(index)} }
	for backend in [Backend.cuda, .vulkan, .metal, .opencl] {
		for kind in [GpuKvType.fp32, .fp16, .q8_0] {
			mut plan := AttentionPlan{ kv_type: kind }
			plan.add('layer', AttentionShape{ query: 4, kv: 4, heads: 1 }, 4, DeviceMemory{ backend: backend })!
			mut probe := &KvUploadProbe{}
			mut handle := ProjectorHandle{ projector: probe }
			words := kind.head_words(4)
			mut prefix := []u32{}
			for position in 0 .. 2 {
				handle.device_attention('layer', query, c, position, 4, 0, &cache, &plan)!
				assert probe.restore.len == 0 && probe.input[7] == u32(kind)
				assert probe.input.len == attention_header + 1 + 4 + words
				prefix << probe.input[probe.input.len - words..]
			}
			handle.gpu_rows.clear()
			handle.device_attention('layer', query, c, 2, 4, 0, &cache, &plan)!
			assert probe.restore.len == if backend == .vulkan { 4 * words } else { 2 * words }
			assert probe.restore[..2 * words] == prefix
			handle.device_attention('layer', query, c, 3, 4, 0, &cache, &plan)!
			assert probe.restore.len == 0
		}
	}
}

fn test_host_cache_35b_budget_counts_packed_rows_and_recurrent_memory() ! {
	c := Config{
		layers:    40
		context:   32768
		heads:     16
		kv_heads:  2
		kv_size:   512
		head_size: 256
		delta:     DeltaConfig{ interval: 4, kernel: 4, head_size: 128, key_heads: 16, value_heads: 32 }
	}
	// Qwen3.5-35B has 30 recurrent blocks and 10 attention blocks.
	for i, kind in [GpuKvType.fp32, .fp16, .q8_0] {
		row_bytes := [40960, 20480, 10880][i]
		budget := u64(30 * (524288 + 24576) * 4) + u64(row_bytes) * 2048
		assert c.max_cache_positions(cache_byte_limit, kind) == [1668, 3337, 6282][i]
		assert c.max_cache_positions(budget, kind) == 2048
		assert c.max_cache_positions(budget - 1, kind) == 2047
		new_cache(c, 2048, budget - 1, kv_type: kind) or {
			assert err.msg().contains('cache capacity')
			continue
		}
		assert false, 'insufficient host cache budget accepted'
	}
}

fn test_packed_host_upload_reuses_exact_words_after_a_gap() ! {
	c := Config{ layers: 2, context: 4, heads: 1, kv_heads: 1, head_size: 32, q_size: 32, kv_size: 32 }
	for kind in [GpuKvType.fp16, .q8_0] {
		mut cache := new_cache(c, 4, cache_byte_limit, kv_type: kind)!
		mut plan := AttentionPlan{ kv_type: kind }
		plan.add('layer', AttentionShape{ query: 32, kv: 32, heads: 1 }, 4, DeviceMemory{ backend: .cuda })!
		mut probe := &KvUploadProbe{}
		mut handle := ProjectorHandle{ projector: probe }
		base := c.kv_size * c.context
		words := kind.head_words(32)
		for i in 0 .. 3 {
			cache.write_kv(base, i, c, []f32{len: 32, init: f32(index + i)}, []f32{len: 32, init: f32(i - index)})!
		}
		handle.device_attention('layer', []f32{len: 32}, c, 2, base, 0, &cache, &plan)!
		assert probe.restore == cache.packed[4 * words..6 * words]
		assert probe.input[probe.input.len - words..] == cache.packed[6 * words..7 * words]
	}
}

fn test_model_rejects_conflicting_kv_formats_and_compact_batch_contexts() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	if _ := open_model(path,
		gpu_attention: true
		n_gpu_layers:  1
		host_kv_type:  .q8_0
		gpu_kv_type:   .fp16
	) {
		assert false, 'host and device formats must agree for compact KV'
	} else {
		assert err.msg().contains('--host-kv-type')
	}
	mut model := open_model(path, host_kv_type: .fp16)!
	defer { model.close() or { panic(err) } }
	if _ := model.new_batch_context({
		0: 8
		1: 8
	}) {
		assert false, 'compact host KV with multiple sequences accepted'
	} else {
		assert err.msg().contains('single sequence')
	}
	if _ := model.new_shared_batch_context({
		0: 8
		1: 8
	}, 8) {
		assert false, 'compact host KV with shared rows accepted'
	}
}

fn test_compact_prefill_across_tiles_and_prefix_reuse() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	tokens := []int{len: prefill_batch_tile + 5, init: 1 + index % 19}
	for kind in [GpuKvType.fp16, .q8_0] {
		mut model := open_model(path, host_kv_type: kind, threads: 2)!
		defer { model.close() or { panic(err) } }
		mut batched := model.new_context(tokens.len + 1)!
		defer { batched.close() }
		mut serial := model.new_context(tokens.len + 1)!
		defer { serial.close() }
		assert model.supports_batched_prefill(batched.backend)
		batched.decode(tokens)!
		assert batched.cache.keys.len == 0 && batched.cache.values.len == 0
		assert batched.cache.packed.len > 0
		// Replace the suffix across the tile boundary, then append one token
		// through the same scratch-based decode path used by the CLI.
		keep := prefill_batch_tile - 1
		batched.truncate_prefix(keep)!
		suffix := [20, 21, 22]
		batched.decode(suffix)!
		for token in tokens[..keep] {
			serial.decode_step(token)!
		}
		for token in suffix {
			serial.decode_step(token)!
		}
		got := batched.decode_step(23)!
		expected := serial.decode_step(23)!
		assert batched.position() == serial.position()
		assert got.len == model.vocab_size()
		for i, value in got {
			assert math.abs(value - expected[i]) < 1e-4
		}
	}
}

fn test_compact_kv_budget_includes_rollback_and_tail_padding() ! {
	c := Config{
		context:   64
		layers:    4
		head_size: 34
		kv_size:   68
		kv_heads:  2
		delta:     DeltaConfig{ interval: 2, kernel: 2, head_size: 4, key_heads: 1, value_heads: 2 }
	}
	// Two scales, nine words for keys and nine for values per KV head.
	_, recurrent := c.cache_elements()
	budget := u64(16 * 2 * 2 * 20 + recurrent) * 4 + c.rollback_bytes(3, 16)
	cache := new_cache(c, 16, budget, kv_type: .q8_0, rollback_slots: 3)!
	assert cache.storage_bytes() == budget
	new_cache(c, 16, budget - 1, kv_type: .q8_0, rollback_slots: 3) or {
		assert err.msg().contains('cache capacity')
		return
	}
	assert false, 'rollback buffers exceeded the budget'
}
