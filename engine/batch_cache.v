module engine

import math

struct CacheCell {
mut:
	position int
	shift    int
}

fn (cache &KvCache) logical_position(row int) int {
	if !isnil(cache.shared) {
		return cache.shared.cells[cache.shared_rows[row]].position
	}
	return if cache.cells.len == 0 { row } else { cache.cells[row].position }
}

fn (context &Context) next_token_position() int {
	return if context.cache.cells.len == 0 && isnil(context.cache.shared) {
		context.position
	} else {
		context.cache.next_position
	}
}

fn (context &Context) token_position_limit() int {
	return if isnil(context.model.position_embedding) {
		int(max_i32)
	} else {
		context.model.config.context
	}
}

fn (context &Context) cache_cells() []CacheCell {
	if !isnil(context.cache.shared) {
		return context.cache.shared_rows.map(context.cache.shared.cells[it])
	}
	if context.cache.cells.len > 0 {
		return context.cache.cells.clone()
	}
	return []CacheCell{len: context.position, init: CacheCell{ position: index }}
}

fn (mut cache KvCache) set_cells(cells []CacheCell, pending bool) {
	cache.cells = cells
	cache.shift_pending = pending
	cache.next_position = 0
	for cell in cells {
		cache.next_position = math.max(cache.next_position, cell.position + 1)
	}
}

fn (mut batch BatchContext) flush_key_shifts() {
	if !isnil(batch.shared) {
		batch.flush_shared_key_shifts()
		return
	}
	mut pending := false
	for _, sequence in batch.sequences {
		if sequence.cache.shift_pending {
			pending = true
			break
		}
	}
	if !pending {
		return
	}
	rope := batch.model.config.phi3_rope
	for _, mut sequence in batch.sequences {
		if sequence.cache.shift_pending || (batch.model.config.phi3 && rope.amplitude != 1) {
			sequence.flush_key_shifts()
		}
	}
}

fn (mut context Context) flush_key_shifts() {
	for row in 0 .. context.position {
		shift := if context.cache.cells.len == 0 { 0 } else { context.cache.cells[row].shift }
		context.model.rotate_cached_key_row(mut context.cache.keys, row, context.capacity, context.capacity,
			shift)
	}
	for mut cell in context.cache.cells {
		cell.shift = 0
	}
	context.cache.shift_pending = false
}

fn (model &Model) rotate_cached_key_row(mut data []f32, row int, stride int, rope_capacity int, shift int) {
	c := model.config
	if c.gemma4.layers.len > 0 {
		model.rotate_gemma4_cache(mut data, row, stride, shift)
		return
	}
	if c.rope_width == 0 || (shift == 0 && (!c.phi3 || c.phi3_rope.amplitude == 1)) {
		return
	}
	cosine, sine := model.decoder_angles(shift, rope_capacity, none)
	local_cosine, local_sine := if c.gemma.sliding_window > 0 {
		ggml_rope_angles(c.rope_width, c.gemma.local_rope_base, c.gemma.local_rope_factor, shift)
	} else {
		[]f32{}, []f32{}
	}
	for layer, weights in model.layers {
		if !c.layer_uses_rope(layer) {
			continue
		}
		start := (layer * stride + row) * c.kv_size
		mut keys := unsafe { data[start..start + c.kv_size] }
		if weights.window > 0 {
			rotate(mut keys, c.head_size, c.rope_layout, local_cosine, local_sine)
		} else {
			rotate(mut keys, c.head_size, c.rope_layout, cosine, sine)
		}
	}
}

// Compact the retained physical rows in their existing order.
// A negative position marks an evicted row in the edit plan.
fn (mut context Context) edit_cache(cells []CacheCell, pending bool) ! {
	mut retained := []CacheCell{cap: cells.len}
	for cell in cells {
		if cell.position >= 0 {
			retained << cell
		}
	}
	if retained.len == 0 {
		context.reset()!
		return
	}
	if retained.len != context.position {
		c := context.model.config
		mut offset := 0
		for layer in 0 .. c.layers {
			width := c.cache_layer_width(layer)
			if width == 0 {
				continue
			}
			base := offset * context.capacity
			offset += width
			mut destination := 0
			for row, cell in cells {
				if cell.position < 0 {
					continue
				}
				if destination != row {
					from := base + row * width
					to := base + destination * width
					for i in 0 .. width {
						context.cache.keys[to + i] = context.cache.keys[from + i]
						context.cache.values[to + i] = context.cache.values[from + i]
					}
				}
				destination++
			}
		}
	}
	context.position = retained.len
	context.cache.set_cells(retained, pending)
}

fn (context &Context) check_cache_edit() ! {
	if context.failed {
		return error('reset the sequence after a failed decode')
	}
	if context.rope_offset != 0 {
		return error('cannot edit positions in a multimodal sequence')
	}
}

// Return the inclusive extent of cached positions, or (-1, -1) for an empty slot.
pub fn (batch &BatchContext) sequence_position_range(id int) !(int, int) {
	sequence := batch.sequence(id)!
	if sequence.failed {
		return error('reset the sequence after a failed decode')
	}
	_, recurrent := sequence.model.config.cache_elements()
	if recurrent > 0 {
		// A hybrid history is available where the attention and recurrent caches meet.
		last := sequence.next_token_position() - 1
		return last, last
	}
	return sequence.position_bounds()
}

fn (context &Context) position_bounds() (int, int) {
	if context.position == 0 {
		return -1, -1
	}
	last := context.next_token_position() - 1
	if context.cache.cells.len == 0 && isnil(context.cache.shared) {
		return 0, last
	}
	mut first := last
	for row in 0 .. context.position {
		first = math.min(first, context.cache.logical_position(row))
	}
	return first, last
}

// Remove cached rows in [start, end). A negative bound means the start or end of the sequence.
pub fn (mut batch BatchContext) remove_sequence_range(id int, start int, end int) ! {
	mut sequence := batch.sequence(id)!
	if start <= 0 && end < 0 {
		sequence.reset()!
		return
	}
	sequence.check_cache_edit()!
	if !isnil(batch.shared) {
		sequence.remove_shared_rows(start, end)
		return
	}
	mut cells := sequence.cache_cells()
	mut changed := false
	for mut cell in cells {
		if cache_position_in_range(cell.position, start, end) {
			cell.position = -1
			changed = true
		}
	}
	if changed {
		_, recurrent := sequence.model.config.cache_elements()
		last := sequence.next_token_position() - 1
		if recurrent > 0 && start > 0 && cache_position_in_range(last, start, end) {
			sequence.restore_recurrent_before(start)!
			sequence.last_logits = []f32{}
		}
		sequence.edit_cache(cells, sequence.cache.shift_pending)!
	}
}

// Retain one sequence and reset the other slots so they can be reused.
pub fn (mut batch BatchContext) keep_sequence(id int) ! {
	batch.sequence(id)!
	for other, mut sequence in batch.sequences {
		if other != id {
			sequence.reset()!
		}
	}
}

// Shift positions in [start, end) by delta and evict rows that move below zero.
pub fn (mut batch BatchContext) shift_sequence_positions(id int, start int, end int, delta int) ! {
	batch.change_cache_positions(id, start, end, delta, 1)!
}

// Divide the positions in [start, end) by divisor using integer truncation.
pub fn (mut batch BatchContext) divide_sequence_positions(id int, start int, end int, divisor int) ! {
	if divisor < 1 {
		return error('position divisor must be positive')
	}
	batch.change_cache_positions(id, start, end, 0, divisor)!
}

fn (mut batch BatchContext) change_cache_positions(id int, start int, end int, delta int, divisor int) ! {
	mut context := batch.sequence(id)!
	if delta == 0 && divisor == 1 {
		return
	}
	context.check_cache_edit()!
	if delta < min_i32 || delta > max_i32 {
		return error('KV position shift exceeds the supported range')
	}
	c := context.model.config
	_, recurrent := c.cache_elements()
	if recurrent > 0 || c.qwen3vl.rope_axes.len > 0 {
		return error('KV position shifts require single-axis attention without recurrent state')
	}
	if !isnil(batch.shared) {
		batch.change_shared_positions(context, start, end, delta, divisor)!
		return
	}
	mut cells := context.cache_cells()
	mut changed := false
	for mut cell in cells {
		if cache_position_in_range(cell.position, start, end) {
			cell = move_cache_cell(cell, delta, divisor, context.token_position_limit())!
			changed = true
		}
	}
	if changed {
		context.edit_cache(cells, true)!
	}
}

fn cache_position_in_range(position int, start int, end int) bool {
	return position >= start && (end < 0 || position < end)
}

fn move_cache_cell(cell CacheCell, delta int, divisor int, limit int) !CacheCell {
	old := cell.position
	position := i64(old / divisor) + i64(delta)
	if position >= limit {
		return error('KV position exceeds the supported range')
	}
	if position < 0 {
		return CacheCell{ position: -1 }
	}
	// The pinned seq_div applies old - new to the cached key rotation.
	key_shift := i64(cell.shift) + if divisor > 1 { old - position } else { i64(delta) }
	if key_shift < min_i32 || key_shift > max_i32 {
		return error('accumulated KV key rotation exceeds the supported range')
	}
	return CacheCell{ position: int(position), shift: int(key_shift) }
}
