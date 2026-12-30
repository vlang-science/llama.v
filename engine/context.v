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
	host_kv_type             GpuKvType
	max_model_bytes          u64 = model_byte_limit
	max_decoded_weight_bytes u64 = f32_weight_byte_limit
	max_gpu_weight_bytes     u64 = model_byte_limit
	max_cache_bytes          u64 = cache_byte_limit
	threads                  int
	no_mmap                  bool
	mlock                    bool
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
	g, mut mappings := read_model_files_with_options(path, options.max_model_bytes, MapOptions{
		no_mmap: options.no_mmap
		mlock:   options.mlock
	})!
	mut model := load_model(&g, options) or {
		close_mappings(mut mappings)
		return err
	}
	model.mappings = mappings
	mut total_size := u64(0)
	for mapping in mappings {
		total_size += mapping.size
		model.lora_budget.max_model_bytes -= mapping.size
	}
	model.file_size = total_size
	return &model
}

fn (mut model Model) ensure_projection_pool() &ProjectionPool {
	// Note: caller holds model.lifecycle when called from new_inference_context.
	if isnil(model.pool) {
		limit := effective_thread_limit(model.options.threads)
		if limit > 1 {
			model.pool = new_projection_pool(limit)
		}
	}
	return model.pool
}

// architecture returns the GGUF general.architecture string.
pub fn (model &Model) architecture() string {
	return model.arch
}

// name returns the GGUF general.name metadata value or the architecture name.
pub fn (model &Model) name() string {
	return if model.model_name != '' { model.model_name } else { model.arch }
}

// chat_template returns the GGUF tokenizer.chat_template metadata string if present.
pub fn (model &Model) chat_template() string {
	return model.chat_template
}

// vocab_size returns the number of entries in the model vocabulary.
pub fn (model &Model) vocab_size() int {
	return model.tokenizer.tokens.len
}

// embedding_size returns the hidden embedding width of the model.
pub fn (model &Model) embedding_size() int {
	return model.config.dim
}

// layer_count returns the number of transformer blocks in the model.
pub fn (model &Model) layer_count() int {
	return model.config.layers
}

// param_count returns the total number of tensor elements stored in the model GGUF.
pub fn (model &Model) param_count() u64 {
	return model.param_count
}

// file_size_bytes returns the total byte size of all mapped GGUF shard files.
pub fn (model &Model) file_size_bytes() u64 {
	return model.file_size
}

// file_type_name returns a human-readable GGML quantization label for the model.
pub fn (model &Model) file_type_name() string {
	if model.has_file_type {
		name := gguf_file_type_label(model.file_type)
		if name != '' {
			return name
		}
	}
	return weight_kind_label(model.dominant_kind)
}

// has_recurrent_layers reports whether the model contains recurrent state layers
// (such as DeltaNet or ShortConv) that cannot be truncated in O(1).
pub fn (model &Model) has_recurrent_layers() bool {
	_, recurrent := model.config.cache_elements()
	return recurrent > 0
}

// active_backend_name returns the configured backend label (CPU, Vulkan, CUDA, Metal, or OpenCL).
pub fn (model &Model) active_backend_name() string {
	return match model.options.backend {
		.cpu { 'CPU' }
		.vulkan { 'Vulkan' }
		.cuda { 'CUDA' }
		.metal { 'Metal' }
		.opencl { 'OpenCL' }
		.gpu { 'GPU' }
	}
}

// bos_token returns the model's beginning-of-sequence token ID, or -1 if unset.
pub fn (model &Model) bos_token() int {
	return model.tokenizer.bos
}

// eos_token returns the model's primary end-of-sequence token ID, or -1 if unset.
pub fn (model &Model) eos_token() int {
	return model.tokenizer.eos
}

// detokenize converts a slice of token IDs back into UTF-8 text.
pub fn (mut model Model) detokenize(tokens []int) string {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed {
		return ''
	}
	mut parts := []string{cap: tokens.len}
	for id in tokens {
		if id >= 0 && id < model.tokenizer.tokens.len {
			parts << model.tokenizer.piece(id)
		}
	}
	return parts.join('')
}

fn gguf_file_type_label(ft u32) string {
	return match ft {
		0 { 'F32' }
		1 { 'F16' }
		2 { 'Q4_0' }
		3 { 'Q4_1' }
		7 { 'Q8_0' }
		8 { 'Q5_0' }
		9 { 'Q5_1' }
		10 { 'Q2_K' }
		11 { 'Q3_K_S' }
		12 { 'Q3_K_M' }
		13 { 'Q3_K_L' }
		14 { 'Q4_K_S' }
		15 { 'Q4_K_M' }
		16 { 'Q5_K_S' }
		17 { 'Q5_K_M' }
		18 { 'Q6_K' }
		19 { 'IQ2_XXS' }
		20 { 'IQ2_XS' }
		21 { 'Q2_K_S' }
		22 { 'IQ3_XS' }
		23 { 'IQ3_XXS' }
		24 { 'IQ1_S' }
		25 { 'IQ4_NL' }
		26 { 'IQ3_S' }
		27 { 'IQ3_M' }
		28 { 'IQ2_S' }
		29 { 'IQ2_M' }
		30 { 'IQ4_XS' }
		31 { 'IQ1_M' }
		32 { 'BF16' }
		36 { 'TQ1_0' }
		37 { 'TQ2_0' }
		38 { 'MXFP4' }
		else { '' }
	}
}

fn weight_kind_label(kind WeightKind) string {
	return match kind {
		.fp32 { 'F32' }
		.fp16 { 'F16' }
		.bf16 { 'BF16' }
		.q4_0 { 'Q4_0' }
		.q4_1 { 'Q4_1' }
		.q5_0 { 'Q5_0' }
		.q5_1 { 'Q5_1' }
		.q8_0 { 'Q8_0' }
		.q2_k { 'Q2_K' }
		.q3_k { 'Q3_K' }
		.q4_k { 'Q4_K' }
		.q5_k { 'Q5_K' }
		.q6_k { 'Q6_K' }
		.iq4_nl { 'IQ4_NL' }
		.iq4_xs { 'IQ4_XS' }
		else { '${kind}'.to_upper() }
	}
}

pub fn (model &Model) context_limit() int {
	return model.config.context
}

pub fn (model &Model) max_cache_positions() i64 {
	return model.config.max_cache_positions(model.options.max_cache_bytes, model.options.host_kv_type)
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
		if !isnil(model.pool) {
			model.pool.close()
			model.pool = unsafe { nil }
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
			kv_type:        model.options.host_kv_type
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

// Bytes allocated for host KV, recurrent state and rollback buffers.
pub fn (context &Context) cache_bytes() u64 {
	return context.cache.storage_bytes()
}

// decode_step appends a single token and returns a borrowed scratch slice of
// the output logits without per-token heap allocation. The returned slice is
// valid until the next decode call on the same context.
pub fn (mut context Context) decode_step(id int) ![]f32 {
	if context.closed {
		return error('context is closed')
	}
	if context.failed {
		return error('reset the context after a failed decode')
	}
	if context.capacity - context.position < 1 {
		return error('token chunk is empty or exceeds remaining context positions')
	}
	if id < 0 || id >= context.model.tokenizer.tokens.len {
		return error('token ID ${id} is outside the model vocabulary')
	}
	context.begin_recurrent_chunk(1)
	return context.decode_token_scratch(id, true, true)
}

// Append tokens and return the logits at the final position in the chunk.
pub fn (mut context Context) decode(tokens []int) ![]f32 {
	if tokens.len == 1 {
		logits := context.decode_step(tokens[0])!
		return logits.clone()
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
	if tokens.len >= 2 && activations == none && context.model.supports_batched_prefill(context.backend)
		&& isnil(context.cache.shared) && context.cache.cells.len == 0
		&& context.cache.rollback.slots == 0 {
		mut start := 0
		for start < tokens.len {
			end := if start + prefill_batch_tile <= tokens.len {
				start + prefill_batch_tile
			} else {
				tokens.len
			}
			tile_len := end - start
			mut entries := []BatchStepEntry{cap: tile_len}
			base_pos := context.position
			for offset in 0 .. tile_len {
				idx := start + offset
				final_token := idx + 1 == tokens.len
				requested := if output_mask.len == 0 { final_token } else { output_mask[idx] }
				pos := base_pos + offset
				entries << BatchStepEntry{
					token_id:    tokens[idx]
					position:    pos
					logical_pos: pos
					context_cap: context.capacity
					need_logits: requested
					remember:    final_token
					cache:       &context.cache
				}
			}
			tile_logits := context.model.forward_batch_tile(entries, mut context.backend) or {
				context.failed = true
				return err
			}
			for offset in 0 .. tile_len {
				entry := entries[offset]
				if entry.remember {
					logits := tile_logits[offset]
					if context.last_logits.len != logits.len {
						context.last_logits = logits.clone()
					} else {
						unsafe {
							C.memcpy(context.last_logits.data, logits.data,
								uint(logits.len) * sizeof(f32))
						}
					}
				}
				if entry.need_logits {
					outputs << BatchLogits{
						position: entry.position
						logits:   tile_logits[offset]
					}
				}
			}
			context.position += tile_len
			start = end
		}
		return outputs
	}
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

fn (mut context Context) decode_token_scratch(id int, output bool, remember bool) ![]f32 {
	position := context.next_token_position()
	if context.cache.rollback.slots > 0 {
		context.cache.record_recurrent_before(position)
	}
	if context.cache.cells.len > 0 {
		context.cache.cells << CacheCell{ position: position }
		context.cache.next_position++
	}
	logits := context.model.forward_scratch(id, context.position, context.capacity,
		output || remember, mut context.cache, mut context.backend,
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

fn (mut context Context) decode_token(id int, output bool, remember bool) ![]f32 {
	logits := context.decode_token_scratch(id, output, remember)!
	return if output { logits.clone() } else { []f32{} }
}

// position returns the number of tokens currently stored in the context KV cache.
pub fn (context &Context) position() int {
	return context.position
}

// capacity returns the maximum token capacity of the context KV cache.
pub fn (context &Context) capacity() int {
	return context.capacity
}

// truncate_prefix rewinds a pure-attention context back to `keep` cached tokens
// in O(1) time so subsequent requests can reuse the shared KV cache prefix.
pub fn (mut context Context) truncate_prefix(keep int) ! {
	if context.closed {
		return error('context is closed')
	}
	if context.failed {
		return error('reset the context after a failed decode')
	}
	if keep < 0 || keep > context.position {
		return error('prefix length ${keep} is outside current position ${context.position}')
	}
	if keep == 0 {
		context.reset()!
		return
	}
	if keep == context.position {
		return
	}
	_, recurrent := context.model.config.cache_elements()
	if recurrent > 0 {
		return error('prefix truncation is not supported on recurrent models')
	}
	if context.cache.cells.len > 0 || !isnil(context.cache.shared) || context.rope_offset != 0 {
		return error('prefix truncation requires a standard linear KV cache')
	}
	context.position = keep
	context.backend.gpu_rows.clear()
	context.cache.rollback.clear()
	context.last_logits = []f32{}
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
