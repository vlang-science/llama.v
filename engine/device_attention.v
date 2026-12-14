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
mut:
	buffers     map[string]int
	kv_bytes    u64
	input_size  int
	output_size int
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
	bytes := u64(positions) * 2 * shape.kv * sizeof(f32)
	if bytes > memory.max_buffer || bytes > max_int || (memory.backend == .vulkan && bytes > packed_buffer_limit) {
		return error('GPU KV buffer for ${name} requires ${bytes} bytes, reduce --ctx-size')
	}
	plan.buffers[name] = int(bytes / sizeof(f32))
	plan.kv_bytes += bytes
	plan.input_size = math.max(plan.input_size, attention_header + shape.heads + shape.query + 2 * shape.kv)
	plan.output_size = math.max(plan.output_size, shape.query)
}

fn (plan &AttentionPlan) workspace_bytes() u64 {
	return (u64(plan.input_size) + u64(plan.output_size)) * sizeof(f32)
}

fn (plan &AttentionPlan) total_bytes() u64 {
	return plan.kv_bytes + plan.workspace_bytes()
}

struct AttentionCall {
	name        string
	heads       int
	input       []f32
	output_size int
	restore     []f32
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
	if position < 0 || position >= words / (2 * c.kv_size) || query.len != c.q_size {
		return error('invalid GPU attention row or query for ${name}')
	}
	mut input := []f32{len: plan.input_size}
	input[0] = f32(position)
	input[1] = f32(if window > 0 { math.max(0, position + 1 - window) } else { 0 })
	input[2] = f32(c.head_size)
	input[3] = f32(c.heads)
	input[4] = f32(c.kv_heads)
	input[5] = causal_attention_scale(c)
	input[6] = c.gemma.attention_cap
	start := attention_header + c.heads
	copy(mut input[attention_header..start], c.alibi_slopes)
	copy(mut input[start..start + c.q_size], query)
	copy_kv_row(mut input[start + c.q_size..], cache, base + position * c.kv_size, c.kv_size)
	mut restore := []f32{}
	if handle.gpu_rows[name] < position {
		restore = []f32{len: words}
		for row in 0 .. position {
			copy_kv_row(mut restore[row * 2 * c.kv_size..], cache, base + row * c.kv_size, c.kv_size)
		}
	}
	call := AttentionCall{ name: name, heads: c.heads, input: input, output_size: plan.output_size, restore: restore }
	output := handle.projector.run_attention(&call)!
	handle.gpu_rows[name] = position + 1
	return output[..c.q_size]
}

fn copy_kv_row(mut dest []f32, cache &KvCache, offset int, width int) {
	copy(mut dest[..width], cache.keys[offset..offset + width])
	copy(mut dest[width..2 * width], cache.values[offset..offset + width])
}

fn (mut cpu CpuProjector) run_attention(_ &AttentionCall) ![]f32 {
	return error('GPU attention requested on CPU')
}
