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
