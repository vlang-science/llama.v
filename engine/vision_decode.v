module engine

// ImagePrompt contains tokenized text and projected image rows in prompt order.
@[noinit]
pub struct ImagePrompt {
	data MediaPrompt
}

pub fn (prompt &ImagePrompt) token_count() int {
	return prompt.data.token_count()
}

// position_count returns the next rotary coordinate for a freshly decoded prompt.
pub fn (prompt &ImagePrompt) position_count() int {
	return prompt.data.position_count()
}

// tokens returns only the text token IDs. Image rows occupy additional positions.
pub fn (prompt &ImagePrompt) tokens() []int {
	return prompt.data.tokens()
}

// prepare_image_prompt replaces each <__media__> marker with an image and its delimiters.
pub fn (mut model Model) prepare_image_prompt(prompt string, images []ImageEmbedding, limit int) !ImagePrompt {
	model.lifecycle.lock()
	defer { model.lifecycle.unlock() }
	if model.closed
		|| (model.arch !in ['gemma3', 'qwen3vl', 'gemma-embedding2'] && !model.causal_gemma4_media()) {
		return error('image prompts require an open image-capable model')
	}
	return ImagePrompt{
		data: model.tokenize_media_prompt(prompt, images.map(MediaInput(it)), limit)!
	}
}

// decode_image_prompt starts a fresh sequence with the prepared image prompt.
pub fn (mut context Context) decode_image_prompt(prompt ImagePrompt, selection []LoraSelection) ![]f32 {
	return context.decode_media_prompt(prompt.data, selection)
}

// decode_image appends one image to an open vision-capable sequence. The caller
// supplies surrounding text tokens when using the model's image delimiters.
pub fn (mut context Context) decode_image(image ImageEmbedding) ![]f32 {
	if context.closed || context.failed
		|| (context.model.arch !in ['gemma3', 'qwen3vl'] && !context.model.causal_gemma4_media()) {
		return error('image decoding requires an open vision-capable context')
	}
	embedding := MediaEmbedding{ rows: image.rows, grid: image.grid, kind: .image }
	context.model.validate_media_rows(embedding, context.capacity - context.position)!
	return context.decode_image_rows(embedding, true)
}

fn (mut context Context) decode_image_rows(embedding MediaEmbedding, need_logits bool) ![]f32 {
	if context.model.arch == 'qwen3vl' {
		return context.decode_qwen3vl_image(embedding, need_logits)
	}
	if context.model.causal_gemma4_media() {
		return context.decode_causal_media_rows(embedding.rows, need_logits, none)
	}
	logits := context.model.forward_image(embedding.rows, context.position, context.capacity, need_logits,
		mut context.cache, mut context.backend) or {
		context.failed = true
		return err
	}
	context.position += embedding.rows.len
	context.last_logits = logits.clone()
	return logits
}

fn (m &Model) forward_image(rows [][]f32, begin int, capacity int, need_logits bool, mut cache KvCache, mut backend ProjectorHandle) ![]f32 {
	c := m.config
	norm_options := RmsNormOptions{ round_variance: true }
	mut hidden := rows.map(it.clone())
	end := begin + hidden.len
	for layer_index, layer in m.layers {
		// This layer must see the entire image block before evaluating any
		// query. Its previously decoded text also remains visible.
		layer_start := layer_index * capacity * c.kv_size
		mut queries := [][]f32{cap: hidden.len}
		for i, row in hidden {
			position := begin + i
			cosine, sine := if layer.window > 0 {
				ggml_rope_angles(c.rope_width, c.gemma.local_rope_base, 1, position)
			} else {
				ggml_rope_angles(c.rope_width, c.rope_base, c.rope_factor, position)
			}
			normalized := rms_norm(row, layer.attn_norm, c.epsilon, norm_options)
			query, _ := layer.attention.cache_query(normalized, c, layer_start + position * c.kv_size,
				cosine, sine, mut cache, mut backend)!
			queries << query
		}
		for i, query in queries {
			projected := layer.attention.project_cached(query, [], c, begin + i, end, layer_start,
				layer.window, cache, mut backend)!
			layer.finish(mut hidden[i], projected, c, layer_index, norm_options, [], [], mut backend)!
		}
	}
	if !need_logits {
		return []f32{}
	}
	embedding := rms_norm(hidden.last(), m.norm, c.epsilon, norm_options)
	return m.project_logits(embedding, mut backend)
}
