module engine

import crypto.sha256
import encoding.binary
import math

const state_magic = 'LVST'
const state_version = u32(1)
const mrope_state_version = u32(2)
const edited_cache_state_version = u32(3)
const state_header_size = 12 + sha256.size
const mrope_state_header_size = state_header_size + 4
const edited_cache_header_size = state_header_size + 4
const state_hash_chunk = u64(1024 * 1024)

fn (mut model Model) snapshot_digest() ![]u8 {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.state_digest.len == 0 {
		model.state_digest = digest_mappings(model.mappings)!
	}
	return model.state_digest
}

fn digest_mappings(mappings []ModelMapping) ![]u8 {
	mut digest := sha256.new()
	for mapping in mappings {
		digest.write(binary.little_endian_get_u64(mapping.size))!
		for start := u64(0); start < mapping.size; start += state_hash_chunk {
			size := int(math.min(state_hash_chunk, mapping.size - start))
			digest.write(unsafe { (mapping.data + start).vbytes(size) })!
		}
	}
	return digest.sum([]u8{})
}

fn lora_snapshot_digest(base []u8, loras []LoraSelection) ![]u8 {
	mut digest := sha256.new()
	digest.write('LVST LoRA'.bytes())!
	digest.write(base)!
	for selection in loras {
		digest.write(selection.adapter.digest)!
		digest.write(binary.little_endian_get_u32(math.f32_bits(selection.scale)))!
	}
	return digest.sum([]u8{})
}

fn (mut context Context) snapshot_digest(position int) ![]u8 {
	mut base := context.model.snapshot_digest()!
	rope := context.model.config.phi3_rope
	if position > 0 && rope.context_dependent() {
		mut digest := sha256.new()
		digest.write('LVST Phi-3 RoPE'.bytes())!
		digest.write(base)!
		mode := if rope.uses_long_factors(context.capacity) { u8(1) } else { u8(0) }
		digest.write([mode])!
		base = digest.sum([]u8{})
	}
	if context.backend.loras.len > 0 {
		base = lora_snapshot_digest(base, context.backend.loras)!
	}
	if isnil(context.backend.control_vector) {
		return base
	}
	mut digest := sha256.new()
	digest.write('LVST control vector'.bytes())!
	digest.write(base)!
	digest.write(context.backend.control_vector.digest)!
	return digest.sum([]u8{})
}

fn (context &Context) snapshot_size(position int, header_size int, has_logits bool) !int {
	_, recurrent := context.model.config.cache_elements()
	words := context.model.config.host_kv_words(context.cache.kv_type)
	logits := if has_logits { context.model.tokenizer.tokens.len } else { 0 }
	size := header_size + (words * position + recurrent + logits) * i64(sizeof(f32)) + sha256.size
	if size > max_int {
		return error('context snapshot exceeds the supported byte range')
	}
	return int(size)
}

// Compact snapshots prefix the F32 recurrent state with each layer's
// populated packed rows. Omit unused capacity so a larger context can
// restore the same bytes without requantizing Q8_0 scales.
fn (context &Context) snapshot_packed(position int) [][]u32 {
	mut arrays := [][]u32{}
	kind := context.cache.kv_type
	if kind == .fp32 { return arrays }
	c := context.model.config
	mut offset := 0
	for i in 0 .. c.layers {
		words := c.layer_kv_words(i, kind)
		if words == 0 { continue }
		arrays << context.cache.packed[offset..offset + position * words]
		offset += context.capacity * words
	}
	return arrays
}

// Return the F32 cache rows and recurrent state in the original order.
fn (context &Context) snapshot_cache(position int) [][]f32 {
	mut arrays := [][]f32{}
	c := context.model.config
	mut offset := 0
	if !isnil(context.cache.shared) {
		pool := context.cache.shared
		for layer in 0 .. c.layers {
			width := c.cache_layer_width(layer)
			if width == 0 {
				continue
			}
			base := offset * pool.capacity
			offset += width
			for slot in context.cache.shared_rows {
				start := base + slot * width
				arrays << unsafe { pool.keys[start..start + width] }
			}
			for slot in context.cache.shared_rows {
				start := base + slot * width
				arrays << unsafe { pool.values[start..start + width] }
			}
		}
		return arrays
	}
	for layer, state in context.cache.recurrent {
		width := c.cache_layer_width(layer)
		if c.delta.recurrent(layer) || c.short_conv.recurrent(layer) {
			arrays << state.history
			arrays << state.memory
		} else if width > 0 && context.cache.kv_type == .fp32 {
			start := offset * context.capacity
			end := start + position * width
			arrays << unsafe { context.cache.keys[start..end] }
			arrays << unsafe { context.cache.values[start..end] }
			offset += width
		}
	}
	return arrays
}

fn (context &Context) snapshot_cells(has_logits bool) ([]CacheCell, bool) {
	if isnil(context.cache.shared) {
		if context.cache.cells.len == 0 && context.position > 0 && !has_logits {
			return context.cache_cells(), context.cache.shift_pending
		}
		return context.cache.cells, context.cache.shift_pending
	}
	if context.position == 0 {
		return []CacheCell{}, false
	}
	pending := context.cache.shared.shift_pending
	if pending || !has_logits {
		return context.cache_cells(), pending
	}
	for row, slot in context.cache.shared_rows {
		if context.cache.shared.cells[slot].position != row {
			return context.cache_cells(), false
		}
	}
	return []CacheCell{}, false
}

// Save the positions, KV cache, recurrent state and last logits as native V state bytes.
pub fn (mut context Context) save_state() ![]u8 {
	if context.closed || context.failed {
		return error('cannot save a closed or failed context')
	}
	has_logits := context.position > 0 && context.last_logits.len > 0
	cells, pending := context.snapshot_cells(has_logits)
	version, header_size := if cells.len > 0 {
		edited_cache_state_version, edited_cache_header_size + context.position * 8
	} else if context.rope_offset != 0 {
		mrope_state_version, mrope_state_header_size
	} else {
		state_version, state_header_size
	}
	size := context.snapshot_size(context.position, header_size, has_logits)!
	model_digest := context.snapshot_digest(context.position)!
	mut data := []u8{len: size}
	for i, value in state_magic.bytes() {
		data[i] = value
	}
	// Versions 1-3 retain their exact encoding for the default F32 format.
	binary.little_endian_put_u32_at(mut data, version | (u32(context.cache.kv_type) << 8), 4)
	binary.little_endian_put_u32_at(mut data, u32(context.position), 8)
	for i, value in model_digest {
		data[12 + i] = value
	}
	if version == mrope_state_version {
		binary.little_endian_put_u32_at(mut data, u32(context.rope_offset), state_header_size)
	} else if version == edited_cache_state_version {
		flags := u32(pending) | (u32(!has_logits) << 1)
		binary.little_endian_put_u32_at(mut data, flags, state_header_size)
		for i, cell in cells {
			offset := edited_cache_header_size + i * 8
			binary.little_endian_put_u32_at(mut data, u32(cell.position), offset)
			binary.little_endian_put_u32_at(mut data, u32(cell.shift), offset + 4)
		}
	}
	mut arrays := context.snapshot_cache(context.position)
	arrays << context.last_logits
	mut offset := header_size
	for words in context.snapshot_packed(context.position) {
		for word in words {
			binary.little_endian_put_u32_at(mut data, word, offset)
			offset += 4
		}
	}
	for values in arrays {
		for value in values {
			binary.little_endian_put_u32_at(mut data, math.f32_bits(value), offset)
			offset += 4
		}
	}
	for i, value in sha256.sum(data[..offset]) {
		data[offset + i] = value
	}
	return data
}

// Restore native V state bytes with matching model and adapter settings.
pub fn (mut context Context) restore_state(data []u8) ! {
	if context.closed {
		return error('context is closed')
	}
	if data.len < state_header_size + sha256.size || data[..4].bytestr() != state_magic {
		return error('unsupported context snapshot header')
	}
	format := binary.little_endian_u32_at(data, 4)
	if format >> 8 != u32(context.cache.kv_type) {
		return error('snapshot host KV type does not match the destination context')
	}
	version := format & 0xff
	position := binary.little_endian_u32_at(data, 8)
	if position > u32(context.capacity) {
		return error('snapshot exceeds the destination context capacity')
	}
	header_size := match version {
		state_version { state_header_size }
		mrope_state_version { mrope_state_header_size }
		edited_cache_state_version { edited_cache_header_size + int(position) * 8 }
		else { return error('unsupported context snapshot version') }
	}
	flags := if version == edited_cache_state_version && data.len >= edited_cache_header_size {
		binary.little_endian_u32_at(data, state_header_size)
	} else {
		u32(0)
	}
	has_logits := position > 0 && flags & 2 == 0
	if data.len != context.snapshot_size(int(position), header_size, has_logits)! {
		return error('invalid context snapshot size')
	}
	footer := data.len - sha256.size
	if sha256.sum(data[..footer]) != data[footer..] {
		return error('invalid context snapshot checksum')
	}
	rope_offset := if version == mrope_state_version {
		binary.little_endian_u32_at(data, state_header_size)
	} else {
		u32(0)
	}
	if version == mrope_state_version
		&& (rope_offset == 0 || rope_offset >= position || context.model.config.qwen3vl.rope_axes.len == 0) {
		return error('invalid M-RoPE offset in context snapshot')
	}
	cells, pending := if version == edited_cache_state_version {
		context.restore_cache_cells(data, int(position), flags)!
	} else {
		[]CacheCell{}, false
	}
	model_digest := context.snapshot_digest(int(position))!
	if data[12..state_header_size] != model_digest {
		if context.model.config.phi3_rope.context_dependent() {
			return error('context snapshot belongs to a different GGUF model, Phi-3 RoPE mode, LoRA selection, or control vector')
		}
		return error('context snapshot belongs to a different GGUF model or LoRA selection or control vector')
	}
	if !isnil(context.cache.shared) {
		context.allocate_snapshot_rows(int(position), cells, pending)!
	}
	mut arrays := context.snapshot_cache(int(position))
	logit_count := if has_logits { context.model.tokenizer.tokens.len } else { 0 }
	context.last_logits = []f32{len: logit_count}
	arrays << context.last_logits
	mut offset := header_size
	mut packed := context.snapshot_packed(int(position))
	for mut words in packed {
		for i in 0 .. words.len {
			words[i] = binary.little_endian_u32_at(data, offset)
			offset += 4
		}
	}
	for mut values in arrays {
		for i in 0 .. values.len {
			values[i] = math.f32_from_bits(binary.little_endian_u32_at(data, offset))
			offset += 4
		}
	}
	context.backend.gpu_rows.clear()
	context.position = int(position)
	context.rope_offset = int(rope_offset)
	if isnil(context.cache.shared) {
		context.cache.set_cells(cells, pending)
	}
	context.cache.rollback.clear()
	context.failed = false
}

fn (context &Context) restore_cache_cells(data []u8, count int, flags u32) !([]CacheCell, bool) {
	pending := flags & 1 != 0
	_, recurrent := context.model.config.cache_elements()
	if count == 0 || flags > 3 || (pending
		&& (recurrent > 0 || context.model.config.qwen3vl.rope_axes.len > 0)) {
		return error('invalid edited cache in context snapshot')
	}
	if context.owns_backend && (recurrent == 0 || flags != 2) {
		return error('restore an edited sequence snapshot in a batch context')
	}
	mut cells := []CacheCell{cap: count}
	limit := u32(context.token_position_limit())
	for i in 0 .. count {
		offset := edited_cache_header_size + i * 8
		position := binary.little_endian_u32_at(data, offset)
		shift := int(i32(binary.little_endian_u32_at(data, offset + 4)))
		if position >= limit || (!pending && shift != 0) {
			return error('invalid KV position or shift in context snapshot')
		}
		if context.owns_backend && position != u32(i) {
			return error('restore an edited sequence snapshot in a batch context')
		}
		cells << CacheCell{ position: int(position), shift: shift }
	}
	if context.owns_backend {
		return []CacheCell{}, false
	}
	return cells, pending
}
