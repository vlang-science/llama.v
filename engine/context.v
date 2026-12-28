module engine

@[params]
pub struct ModelOptions {
pub mut:
	backend Backend
	// Unset preserves the original backend. -1 fits available memory, 0 forces CPU.
	n_gpu_layers ?int
	cpu_moe      bool
	// Empty selects a balanced automatic budget. Non-empty IDs are zero based.
	gpu_experts              ?[]int
	dynamic_experts          bool
	gpu_attention            bool
	gpu_kv_type              ?GpuKvType
	max_model_bytes          u64 = model_byte_limit
	max_decoded_weight_bytes u64 = f32_weight_byte_limit
	max_gpu_weight_bytes     u64 = model_byte_limit
	max_cache_bytes          u64 = cache_byte_limit
}

@[params]
pub struct TokenizeOptions {
pub:
	add_bos bool = true
	add_eos bool = true
}

@[params]
pub struct ContextOptions {
pub:
	loras                    []LoraSelection
	control_vector           &ControlVector = unsafe { nil }
	recurrent_rollback_slots int
}

// A Model owns its read-only GGUF mappings. It must outlive its contexts.
pub fn open_model(path string, options ModelOptions) !&Model {
	g, mut mappings := read_model_files(path, options.max_model_bytes)!
	mut model := load_model(&g, options) or {
		close_mappings(mut mappings)
		return err
	}
	model.mappings = mappings
	for mapping in mappings {
		model.lora_budget.max_model_bytes -= mapping.size
	}
	return &model
}

pub fn (model &Model) architecture() string {
	return model.arch
}

pub fn (model &Model) context_limit() int {
	return model.config.context
}

pub fn (model &Model) max_cache_positions() i64 {
	return model.config.max_cache_positions(model.options.max_cache_bytes)
}

pub fn (mut model Model) tokenize(text string, limit int, options TokenizeOptions) ![]int {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return error('model is closed')
	}
	return model.tokenizer.encode_prompt(text, limit, options)
}

pub fn (mut model Model) token_label(id int) string {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed || id < 0 || id >= model.tokenizer.tokens.len {
		return ''
	}
	return model.tokenizer.tokens[id]
}

pub fn (mut model Model) token_piece(id int) string {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed || id < 0 || id >= model.tokenizer.tokens.len {
		return ''
	}
	return model.tokenizer.piece(id)
}

pub fn (mut model Model) is_end(id int) bool {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	return !model.closed && id >= 0 && id < model.tokenizer.tokens.len
		&& model.tokenizer.is_end(id)
}

pub fn (mut model Model) close() ! {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.live_contexts > 0 {
		return error('close the model contexts before closing the model')
	}
	if !model.closed {
		if !isnil(model.offload) {
			model.offload.close_pending()
		}
		for mut adapter in model.lora_adapters {
			close_mappings(mut adapter.mappings)
			adapter.weights.clear()
		}
		model.lora_adapters.clear()
		close_mappings(mut model.mappings)
		model.closed = true
	}
}

// Each Context holds one sequence. Use a separate Context for each caller.
@[heap; noinit]
pub struct Context {
	capacity int
mut:
	model        &Model
	cache        KvCache
	backend      &ProjectorHandle
	owns_backend bool
	position     int
	rope_offset  int
	last_logits  []f32
	failed       bool
	closed       bool
}

pub fn (mut model Model) new_context(positions int, options ContextOptions) !&Context {
	if model.config.bidirectional {
		return error('this model provides bidirectional embeddings. Use Model.embed')
	}
	return model.new_inference_context(positions, options)
}

fn (mut model Model) new_inference_context(positions int, options ContextOptions) !&Context {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return error('model is closed')
	}
	if positions < 1 || positions > model.config.context {
		return error('context positions must be between 1 and ${model.config.context}')
	}
	cache := if model.config.bidirectional {
		KvCache{}
	} else {
		new_cache(model.config, positions, model.options.max_cache_bytes,
			rollback_slots: options.recurrent_rollback_slots
		)!
	}
	backend := model.new_projector_handle(options, cache.storage_bytes(), positions)!
	model.live_contexts++
	return &Context{ capacity: positions, model: model, cache: cache, backend: backend, owns_backend: true }
}

// set_loras applies a new selection to subsequent tokens. Previously
// computed logits and cached states stay available for the sequence.
pub fn (mut context Context) set_loras(selection []LoraSelection) ! {
	if context.closed {
		return error('context is closed')
	}
	context.backend.loras = context.model.resolve_loras(selection)!
}

pub struct BatchLogits {
pub:
	position int
	logits   []f32
}

// Append tokens and return the logits at the final position in the chunk.
pub fn (mut context Context) decode(tokens []int) ![]f32 {
	if tokens.len == 1 {
		if context.closed {
			return error('context is closed')
		}
		if context.failed {
			return error('reset the context after a failed decode')
		}
		if context.capacity - context.position < 1 {
			return error('token chunk is empty or exceeds remaining context positions')
		}
		id := tokens[0]
		if id < 0 || id >= context.model.tokenizer.tokens.len {
			return error('token ID ${id} is outside the model vocabulary')
		}
		context.begin_recurrent_chunk(1)
		return context.decode_token(id, true, true)
	}
	outputs := context.decode_tokens(tokens, [], none)!
	return outputs[0].logits
}

// decode_prompt starts a fresh sequence. Activated adapters take effect from
// the first token of their last matching invocation in the prompt.
pub fn (mut context Context) decode_prompt(tokens []int, selection []LoraSelection) ![]f32 {
	if context.closed || context.position != 0 {
		return error('prompt decoding needs an open context at position zero')
	}
	loras := context.model.resolve_loras(selection)!
	activations := lora_activations(loras, tokens)
	outputs := context.decode_tokens(tokens, [], activations)!
	return outputs[0].logits
}

// Append a single-sequence batch. Each true mask entry returns the logits at
// that input token's absolute position. The final logits are kept in the state.
pub fn (mut context Context) decode_batch(tokens []int, output_mask []bool) ![]BatchLogits {
	if output_mask.len != tokens.len {
		return error('batch output mask must contain one entry per token')
	}
	return context.decode_tokens(tokens, output_mask, none)
}

fn (mut context Context) decode_tokens(tokens []int, output_mask []bool, activations ?[]LoraActivation) ![]BatchLogits {
	if context.closed {
		return error('context is closed')
	}
	if context.failed {
		return error('reset the context after a failed decode')
	}
	if tokens.len == 0 || tokens.len > context.capacity - context.position {
		return error('token chunk is empty or exceeds remaining context positions')
	}
	for id in tokens {
		if id < 0 || id >= context.model.tokenizer.tokens.len {
			return error('token ID ${id} is outside the model vocabulary')
		}
	}
	context.begin_recurrent_chunk(tokens.len)
	mut outputs := []BatchLogits{}
	for i, id in tokens {
		final_token := i + 1 == tokens.len
		requested := if output_mask.len == 0 { final_token } else { output_mask[i] }
		position := context.next_token_position()
		if schedule := activations {
			context.backend.activate_loras(schedule, position)
		}
		logits := context.decode_token(id, requested, final_token)!
		if requested {
			outputs << BatchLogits{ position: position, logits: logits }
		}
	}
	return outputs
}

fn (mut context Context) decode_token(id int, output bool, remember bool) ![]f32 {
	position := context.next_token_position()
	if context.cache.rollback.slots > 0 {
		context.cache.record_recurrent_before(position)
	}
	if context.cache.cells.len > 0 {
		context.cache.cells << CacheCell{ position: position }
		context.cache.next_position++
	}
	logits := context.model.forward(id, context.position, context.capacity, output || remember,
		mut context.cache, mut context.backend,
		rope: mrope_text_position(position - context.rope_offset)
	) or {
		context.failed = true
		return err
	}
	if remember {
		if context.last_logits.len != logits.len {
			context.last_logits = logits.clone()
		} else {
			unsafe {
				C.memcpy(context.last_logits.data, logits.data, uint(logits.len) * sizeof(f32))
			}
		}
	}
	if context.cache.rollback.slot >= 0 && context.cache.rollback.slots > 0 {
		context.cache.rollback.count = context.cache.rollback.slot + 1
	}
	context.position++
	return logits
}

// Return a copy of the logits from the most recent decode or restored state.
pub fn (context &Context) logits() ![]f32 {
	if context.closed || context.failed || context.position == 0 || context.last_logits.len == 0 {
		return error('context has no current logits')
	}
	return context.last_logits.clone()
}

pub fn (mut context Context) reset() ! {
	if context.closed {
		return error('context is closed')
	}
	// Attention overwrites cache rows before reading them. Recurrent state
	// consumes values from previous steps and must be zeroed explicitly.
	for mut state in context.cache.recurrent {
		for i in 0 .. state.history.len {
			state.history[i] = 0
		}
		for i in 0 .. state.memory.len {
			state.memory[i] = 0
		}
	}
	context.backend.gpu_rows.clear()
	context.position = 0
	context.rope_offset = 0
	context.cache.release_shared_rows()
	context.cache.set_cells([], false)
	context.cache.rollback.clear()
	context.failed = false
	context.last_logits = []f32{}
}

pub fn (mut context Context) close() {
	if context.closed {
		return
	}
	if context.owns_backend {
		context.backend.close()
	}
	context.cache.release_shared_rows()
	context.cache = KvCache{}
	context.last_logits = []f32{}
	context.closed = true
	context.model.lifecycle.lock()
	context.model.live_contexts--
	context.model.lifecycle.unlock()
}
