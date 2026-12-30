module engine

import math

const attention_header = 8
const attention_lanes = 64

@[markused]
fn include_attention(source string) string {
	return source.replace('#include "attention.h"', $embed_file('../shaders/attention.h').to_string())
}

struct AttentionShape {
	query int
	kv    int
	heads int
}

struct AttentionPlan {
	kv_type GpuKvType
mut:
	full_restore bool
	buffers      map[string]int
	kv_bytes     u64
	input_size   int
	output_size  int
}

fn (mut layout OffloadLayout) configure_attention(c Config, enabled bool) ! {
	if !enabled { return }
	if c.bidirectional || layout.requested == 0 {
		return error('--gpu-attention requires a causal decoder and GPU layers')
	}
	for index in 0 .. c.layers {
		if c.delta.recurrent(index) || c.short_conv.recurrent(index) { continue }
		shape := if c.gemma4.layers.len > 0 { c.gemma4.layers[index].layer_config(c) } else { c }
		if shape.head_size > attention_lanes * 8 {
			return error('GPU attention supports head dimensions through 512')
		}
		layout.attention_shapes['blk.${index}.attn_output.weight'] = AttentionShape{
			query: shape.q_size
			kv:    shape.kv_size
			heads: shape.heads
		}
	}
	if layout.attention_shapes.len == 0 { return error('model has no full attention layers') }
}

// One interleaved K/V buffer per full attention layer. Recurrent layers use
// their existing DeltaNet state. The input and output are shared by all layers.
fn (mut plan AttentionPlan) add(name string, shape AttentionShape, positions int, memory DeviceMemory) ! {
	if positions == 0 { return }
	width := shape.query / shape.heads
	row_words := plan.kv_type.head_words(width) * (shape.kv / width)
	bytes := u64(positions) * row_words * sizeof(u32)
	if bytes > memory.max_buffer || bytes > max_int || (memory.backend == .vulkan && bytes > packed_buffer_limit) {
		return error('GPU KV buffer for ${name} requires ${bytes} bytes, reduce --ctx-size')
	}
	plan.full_restore = memory.backend == .vulkan
	plan.buffers[name] = int(bytes / sizeof(u32))
	plan.kv_bytes += bytes
	plan.input_size = math.max(plan.input_size, attention_header + shape.heads + shape.query + row_words)
	plan.output_size = math.max(plan.output_size, shape.query)
}

fn (plan &AttentionPlan) workspace_bytes() u64 {
	return u64(plan.input_size) * sizeof(u32) + u64(plan.output_size) * sizeof(f32)
}

fn (plan &AttentionPlan) total_bytes() u64 {
	return plan.kv_bytes + plan.workspace_bytes()
}

struct AttentionCall {
	name        string
	heads       int
	input       []u32
	output_size int
	restore     []u32
}

fn causal_attention_scale(c Config) f32 {
	return if c.gemma.query_scale > 0 || c.phi3 || c.prescale_query {
		f32(1)
	} else {
		f32(1.0 / math.sqrt(c.head_size))
	}
}

// Normal decode transfers only the current row. The host mirror supports
// snapshots, edited sequences and non-causal media spans. A gap (restore or
// skipped query) repopulates the prefix once. Rollback overwrites the suffix.
fn (mut handle ProjectorHandle) device_attention(name string, query []f32, c Config, position int, base int, window int, cache &KvCache, plan &AttentionPlan) ![]f32 {
	words := plan.buffers[name]
	row_words := plan.kv_type.head_words(c.head_size) * c.kv_heads
	if position < 0 || position >= words / row_words || query.len != c.q_size {
		return error('invalid GPU attention row or query for ${name}')
	}
	if handle.scratch.device_attn_in.len != plan.input_size {
		handle.scratch.device_attn_in = []u32{len: plan.input_size}
	}
	mut input := unsafe { handle.scratch.device_attn_in }
	unsafe {
		C.memset(input.data, 0, uint(plan.input_size) * sizeof(u32))
	}
	input[0] = u32(position)
	input[1] = u32(if window > 0 { math.max(0, position + 1 - window) } else { 0 })
	input[2] = u32(c.head_size)
	input[3] = u32(c.heads)
	input[4] = u32(c.kv_heads)
	input[5] = math.f32_bits(causal_attention_scale(c))
	input[6] = math.f32_bits(c.gemma.attention_cap)
	input[7] = u32(plan.kv_type)
	start := attention_header + c.heads
	for i, slope in c.alibi_slopes { input[attention_header + i] = math.f32_bits(slope) }
	for i, value in query { input[start + i] = math.f32_bits(value) }
	plan.kv_type.copy_row(mut input[start + c.q_size..], cache, base, position, c)!
	mut restore := []u32{}
	if handle.gpu_rows[name] < position {
		// VSL's Vulkan buffer.load requires the full allocation. Other backends
		// can copy only the initialized prefix, independent of total capacity.
		count := if plan.full_restore { words } else { position * row_words }
		if cache.kv_type != .fp32 {
			// The synchronous backend can read the layer directly. No second
			// context-sized host buffer is needed during restore.
			offset := cache.packed_offsets[base]
			restore = cache.packed[offset..offset + count]
		} else {
			restore = []u32{len: count}
			for row in 0 .. position {
				plan.kv_type.copy_row(mut restore[row * row_words..], cache, base, row, c)!
			}
		}
	}
	call := AttentionCall{ name: name, heads: c.heads, input: input, output_size: plan.output_size, restore: restore }
	output := handle.projector.run_attention(&call)!
	handle.gpu_rows[name] = position + 1
	return output[..c.q_size]
}

fn (kind GpuKvType) copy_row(mut dest []u32, cache &KvCache, base int, position int, c Config) ! {
	if cache.kv_type != .fp32 {
		start := cache.packed_offset(base, position, c)
		words := kind.head_words(c.head_size) * c.kv_heads
		copy(mut dest[..words], cache.packed[start..start + words])
		return
	}
	offset := base + position * c.kv_size
	end := offset + c.kv_size
	kind.pack_row(mut dest, cache.keys[offset..end], cache.values[offset..end], c.head_size)!
}

fn (mut cpu CpuProjector) run_attention(_ &AttentionCall) ![]f32 {
	return error('GPU attention requested on CPU')
}
