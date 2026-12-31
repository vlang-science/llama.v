module engine

pub struct BatchToken {
pub:
	sequence_id int // The sequence whose history supplies attention.
	token_id    int
	output      bool
	shared_with []int // Additional members of the same KV cell.
}

pub struct SequenceLogits {
pub:
	sequence_id int
	position    int
	logits      []f32
	shared_with []int
}

// A BatchContext holds several sequences on one projection backend.
@[heap; noinit]
pub struct BatchContext {
mut:
	backend   &ProjectorHandle
	model     &Model
	sequences map[int]&Context
	shared    &SharedKvCache = unsafe { nil }
	closed    bool
}

pub fn (mut model Model) new_batch_context(sequence_positions map[int]int, options ContextOptions) !&BatchContext {
	return model.make_batch_context(sequence_positions, none, options)
}

// Allocate one pool of KV cells for attention-only sequences. A shared token
// uses one cell regardless of the number of sequence IDs it belongs to.
pub fn (mut model Model) new_shared_batch_context(sequence_positions map[int]int, cache_capacity int, options ContextOptions) !&BatchContext {
	return model.make_batch_context(sequence_positions, cache_capacity, options)
}

fn (mut model Model) make_batch_context(sequence_positions map[int]int, shared_capacity ?int, options ContextOptions) !&BatchContext {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return error('model is closed')
	}
	if model.config.bidirectional {
		return error('this model provides bidirectional embeddings. Use Model.embed')
	}
	if model.options.host_kv_type != .fp32 {
		return error('compact host KV requires a single sequence, use new_context or F32 for batch contexts')
	}
	if sequence_positions.len == 0 {
		return error('a batch context needs at least one sequence')
	}
	if options.recurrent_rollback_slots < 0 {
		return error('recurrent rollback slots cannot be negative')
	}
	attention, recurrent := model.config.cache_elements()
	mut remaining := model.options.max_cache_bytes
	mut rope_capacity := 0
	for sequence, positions in sequence_positions {
		if positions < 1 || positions > model.config.context {
			return error('sequence ${sequence} capacity must be between 1 and ${model.config.context}')
		}
		if shared_capacity != none {
			rope := model.config.phi3_rope
			if rope_capacity != 0 && rope.context_dependent()
				&& rope.uses_long_factors(rope_capacity) != rope.uses_long_factors(positions) {
				return error('shared batch sequences require the same Phi-3 RoPE mode')
			}
			rope_capacity = positions
		} else {
			rollback_bytes := model.config.rollback_bytes(options.recurrent_rollback_slots,
				positions)
			bytes := u64(2 * attention * positions + recurrent) * sizeof(f32) + rollback_bytes
			if bytes > remaining || i64(positions) > model.config.max_cache_positions(remaining - rollback_bytes, .fp32) {
				return error('batch sequence caches exceed the context cache budget')
			}
			remaining -= bytes
		}
	}
	shared := if capacity := shared_capacity {
		new_shared_kv_cache(attention, recurrent, capacity, rope_capacity, remaining)!
	} else {
		&SharedKvCache(unsafe { nil })
	}
	cache_bytes := if isnil(shared) {
		model.options.max_cache_bytes - remaining
	} else {
		u64(shared.keys.len) * 2 * sizeof(f32)
	}
	mut backend := model.new_projector_handle(options, cache_bytes, 0)!
	mut sequences := map[int]&Context{}
	for sequence, positions in sequence_positions {
		cache := if isnil(shared) {
			new_cache(model.config, positions, model.options.max_cache_bytes,
				rollback_slots: options.recurrent_rollback_slots
			) or {
				backend.close()
				return err
			}
		} else {
			KvCache{ shared: shared }
		}
		sequences[sequence] = &Context{
			capacity: positions
			model:    model
			cache:    cache
			backend:  backend
		}
	}
	model.live_contexts += sequences.len
	return &BatchContext{ backend: backend, model: model, sequences: sequences, shared: shared }
}

// set_loras switches the adapters for future tokens in every batch sequence.
pub fn (mut batch BatchContext) set_loras(selection []LoraSelection) ! {
	if batch.closed {
		return error('batch context is closed')
	}
	batch.backend.loras = batch.model.resolve_loras(selection)!
}

fn (batch &BatchContext) sequence(id int) !&Context {
	if batch.closed {
		return error('batch context is closed')
	}
	return batch.sequences[id] or { error('unknown sequence ID ${id}') }
}

// Decode interleaved tokens in input order and return the requested logits in that order.
pub fn (mut batch BatchContext) decode(tokens []BatchToken) ![]SequenceLogits {
	if tokens.len == 0 {
		return error('batch is empty')
	}
	if batch.closed {
		return error('batch context is closed')
	}
	if !isnil(batch.shared) && tokens.len > batch.shared.available() {
		return error('batch exceeds the available shared KV cells')
	}
	mut pending := map[int]int{}
	for token in tokens {
		if token.token_id < 0 || token.token_id >= batch.model.tokenizer.tokens.len {
			return error('token ID ${token.token_id} is outside the model vocabulary')
		}
		batch.check_batch_token(token, mut pending)!
	}
	batch.flush_key_shifts()
	for id, count in pending {
		mut sequence := batch.sequence(id)!
		sequence.begin_recurrent_chunk(count)
	}
	mut outputs := []SequenceLogits{}
	if tokens.len >= 2 && isnil(batch.shared) && batch.model.supports_batched_prefill(batch.backend) {
		mut can_batch := true
		for id, _ in pending {
			seq := batch.sequence(id)!
			if seq.cache.cells.len > 0 || seq.cache.rollback.slots > 0 {
				can_batch = false
				break
			}
		}
		if can_batch {
			mut start := 0
			for start < tokens.len {
				end := if start + prefill_batch_tile <= tokens.len {
					start + prefill_batch_tile
				} else {
					tokens.len
				}
				tile_len := end - start
				mut entries := []BatchStepEntry{cap: tile_len}
				mut tile_seqs := []&Context{cap: tile_len}
				mut seq_offsets := map[int]int{}
				for offset in 0 .. tile_len {
					tok := tokens[start + offset]
					mut seq := batch.sequence(tok.sequence_id)!
					cur_off := seq_offsets[tok.sequence_id]
					seq_offsets[tok.sequence_id] = cur_off + 1
					pos := seq.position + cur_off
					pending[tok.sequence_id]--
					entries << BatchStepEntry{
						token_id:    tok.token_id
						position:    pos
						logical_pos: pos
						context_cap: seq.capacity
						need_logits: tok.output
						remember:    pending[tok.sequence_id] == 0
						cache:       &seq.cache
					}
					tile_seqs << seq
				}
				tile_logits := batch.model.forward_batch_tile(entries, mut batch.backend) or {
					for mut seq in tile_seqs {
						seq.failed = true
					}
					return err
				}
				for offset in 0 .. tile_len {
					tok := tokens[start + offset]
					entry := entries[offset]
					mut seq := tile_seqs[offset]
					if entry.remember {
						logits := tile_logits[offset]
						if seq.last_logits.len != logits.len {
							seq.last_logits = logits.clone()
						} else {
							unsafe {
								C.memcpy(seq.last_logits.data, logits.data,
									uint(logits.len) * sizeof(f32))
							}
						}
					}
					if tok.output {
						outputs << SequenceLogits{
							sequence_id: tok.sequence_id
							position:    entry.position
							logits:      tile_logits[offset]
							shared_with: tok.shared_with.clone()
						}
					}
					seq.position++
				}
				start = end
			}
			return outputs
		}
	}
	for token in tokens {
		mut sequence := batch.sequence(token.sequence_id)!
		position := sequence.next_token_position()
		pending[token.sequence_id]--
		logits := if isnil(batch.shared) {
			sequence.decode_token(token.token_id, token.output, pending[token.sequence_id] == 0)!
		} else {
			batch.decode_shared_token(token, mut sequence, mut pending)!
		}
		if token.output {
			outputs << SequenceLogits{ sequence_id: token.sequence_id, position: position, logits: logits, shared_with: token.shared_with.clone() }
		}
	}
	return outputs
}

fn (batch &BatchContext) check_batch_token(token BatchToken, mut pending map[int]int) ! {
	primary := batch.sequence(token.sequence_id)!
	primary.check_batch_position(token.sequence_id, mut pending)!
	if token.shared_with.len == 0 {
		return
	}
	if isnil(batch.shared) {
		return error('a token with multiple sequence IDs requires a shared batch context')
	}
	first, last := primary.position_bounds()
	mut seen := {
		token.sequence_id: true
	}
	for id in token.shared_with {
		if seen[id] {
			return error('a batch token contains duplicate sequence ID ${id}')
		}
		seen[id] = true
		sequence := batch.sequence(id)!
		sequence.check_batch_position(id, mut pending)!
		other_first, other_last := sequence.position_bounds()
		if first != other_first || last != other_last || primary.rope_offset != sequence.rope_offset
			|| pending[token.sequence_id] != pending[id] {
			return error('shared token sequences must have matching position bounds and RoPE offsets')
		}
	}
}

fn (sequence &Context) check_batch_position(id int, mut pending map[int]int) ! {
	if sequence.failed {
		return error('reset sequence ${id} after a failed decode')
	}
	pending[id]++
	if pending[id] > sequence.capacity - sequence.position {
		return error('batch exceeds the remaining positions for sequence ${id}')
	}
	if i64(sequence.next_token_position()) + pending[id] > sequence.token_position_limit() {
		return error('batch exceeds the position limit for sequence ${id}')
	}
}

pub fn (mut batch BatchContext) reset_sequence(id int) ! {
	mut sequence := batch.sequence(id)!
	sequence.reset()!
}

// Copy the populated prefix and recurrent state into another sequence slot.
pub fn (mut batch BatchContext) copy_sequence(source_id int, destination_id int) ! {
	source := batch.sequence(source_id)!
	mut destination := batch.sequence(destination_id)!
	if source_id == destination_id {
		return
	}
	if source.failed {
		return error('reset sequence ${source_id} after a failed decode')
	}
	if source.position > destination.capacity {
		return error('source prefix exceeds the destination sequence capacity')
	}
	rope := batch.model.config.phi3_rope
	if source.position > 0 && rope.context_dependent()
		&& rope.uses_long_factors(source.capacity) != rope.uses_long_factors(destination.capacity) {
		return error('cannot copy a prefix across different Phi-3 RoPE modes')
	}
	if isnil(batch.shared) {
		source_arrays := source.snapshot_cache(source.position)
		mut destination_arrays := destination.snapshot_cache(source.position)
		for i, mut values in destination_arrays {
			copy(mut values, source_arrays[i])
		}
		destination.cache.set_cells(source.cache.cells.clone(), source.cache.shift_pending)
	} else {
		destination.cache.release_shared_rows()
		for slot in source.cache.shared_rows {
			destination.cache.retain_shared_row(slot)
		}
	}
	destination.last_logits = source.last_logits.clone()
	destination.position = source.position
	destination.rope_offset = source.rope_offset
	destination.cache.rollback.clear()
	destination.failed = false
}

pub fn (batch &BatchContext) sequence_logits(id int) ![]f32 {
	sequence := batch.sequence(id)!
	return sequence.logits()
}

pub fn (mut batch BatchContext) save_sequence(id int) ![]u8 {
	mut sequence := batch.sequence(id)!
	return sequence.save_state()
}

pub fn (mut batch BatchContext) restore_sequence(id int, data []u8) ! {
	mut sequence := batch.sequence(id)!
	sequence.restore_state(data)!
}

pub fn (mut batch BatchContext) close() {
	if batch.closed {
		return
	}
	batch.backend.close()
	for _, mut sequence in batch.sequences {
		sequence.close()
	}
	batch.shared = unsafe { nil }
	batch.closed = true
}
