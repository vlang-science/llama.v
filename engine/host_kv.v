module engine

// Compact host rows use the same format as GPU attention. Avoid
// rounding twice or expanding a quantized row during transfers.
pub fn (options ModelOptions) validate_kv_types() ! {
	if device := options.gpu_kv_type {
		if !options.gpu_attention {
			return error('--gpu-kv-type requires --gpu-attention')
		}
		if options.host_kv_type != .fp32 && options.host_kv_type != device {
			return error('set --gpu-kv-type to match compact --host-kv-type or omit --gpu-kv-type')
		}
	}
}

fn (c Config) layer_kv_words(layer int, kind GpuKvType) int {
	width := c.cache_layer_width(layer)
	if width == 0 { return 0 }
	head := if c.gemma4.layers.len > 0 {
		c.gemma4.layers[layer].attention.head_size
	} else {
		c.head_size
	}
	return (width / head) * kind.head_words(head)
}

// Count K and V together. Recurrent layers and Gemma layers that share
// another layer's cache have no storage of their own.
fn (c Config) host_kv_words(kind GpuKvType) i64 {
	if kind == .fp32 {
		width, _ := c.cache_elements()
		return 2 * width
	}
	mut words := i64(0)
	for i in 0 .. c.layers {
		words += c.layer_kv_words(i, kind)
	}
	return words
}

fn (cache &KvCache) packed_offset(base int, row int, c Config) int {
	return cache.packed_offsets[base] + row * c.kv_heads * cache.kv_type.head_words(c.head_size)
}

// Reserve space after the active scores for a single unpacked KV head.
// Both prefill and decode reuse this workspace across layers.
@[inline]
fn (kind GpuKvType) score_buffer_len(positions int, head_size int) int {
	return if kind == .fp32 { positions } else { positions + head_size }
}

// The attention loop specializes on the row type. F32 keeps its original
// slices. Compact storage reuses a single F32 head for dot and axpy.
struct DenseKvRows {
	keys   []f32
	values []f32
}

struct PackedKvRows {
	data  []u32
	kind  GpuKvType
	words int
}

@[inline]
fn (rows DenseKvRows) head(row int, head int, c Config, side int, mut _ []f32) []f32 {
	offset := row * c.kv_size + head * c.head_size
	if side == 0 {
		return unsafe { rows.keys[offset..offset + c.head_size] }
	}
	return unsafe { rows.values[offset..offset + c.head_size] }
}

@[inline]
fn (rows PackedKvRows) head(row int, head int, c Config, side int, mut scratch []f32) []f32 {
	offset := (row * c.kv_heads + head) * rows.words
	shift := 16 * side
	if rows.kind == .fp16 {
		for i in 0 .. scratch.len {
			scratch[i] = half_to_float(u16(rows.data[offset + i] >> shift))
		}
	} else {
		scales := (scratch.len + 31) / 32
		plane := offset + scales + side * ((scratch.len + 3) / 4)
		for block in 0 .. scales {
			scale := half_to_float(u16(rows.data[offset + block] >> shift))
			start := block * 32
			end := if start + 32 > scratch.len { scratch.len } else { start + 32 }
			for i in start .. end {
				code := i8(rows.data[plane + i / 4] >> (8 * (i % 4)))
				scratch[i] = scale * f32(code)
			}
		}
	}
	return scratch
}
