module engine

import math
import vsl.float.float32

struct EmbeddingHead {
	first  &WeightMatrix = unsafe { nil }
	second &WeightMatrix = unsafe { nil }
}

fn load_gemma_embedding_head(g &Gguf, width int) !EmbeddingHead {
	arch := 'gemma-embedding'
	mut intermediate := width
	first := if 'dense_2.weight' in g.tensors {
		input := g.value[u32]('${arch}.dense_2_feat_in')!
		output := g.value[u32]('${arch}.dense_2_feat_out')!
		if input != u32(width) || output == 0 || output > max_int {
			return error('invalid EmbeddingGemma first dense projection dimensions')
		}
		intermediate = int(output)
		g.matrix('dense_2.weight', intermediate, width)!
	} else {
		&WeightMatrix(unsafe { nil })
	}
	second := if 'dense_3.weight' in g.tensors {
		input := g.value[u32]('${arch}.dense_3_feat_in')!
		output := g.value[u32]('${arch}.dense_3_feat_out')!
		if input != u32(intermediate) || output != u32(width) {
			return error('invalid EmbeddingGemma second dense projection dimensions')
		}
		g.matrix('dense_3.weight', width, intermediate)!
	} else {
		if intermediate != width {
			return error('EmbeddingGemma requires a second dense projection to restore the embedding width')
		}
		&WeightMatrix(unsafe { nil })
	}
	return EmbeddingHead{ first: first, second: second }
}

fn symmetric_attention_bounds(position int, positions int, window int) (int, int) {
	radius := window / 2
	return math.max(0, position - radius), math.min(positions, position + radius + 1)
}

fn (mut model Model) embed_bidirectional(tokens []int, media_rows [][]f32, pooling EmbeddingPooling, options EmbeddingOptions) ![][]f32 {
	c := model.config
	positions := tokens.len
	encoder := c.embedding_gemma2
	max_kv := math.max(c.kv_size, encoder.max_kv)
	max_query := math.max(c.q_size, encoder.max_query)
	width := u64(c.dim) + u64(max_query) + 2 * u64(max_kv) + u64(encoder.layer_width) * u64(c.layers)
	if u64(positions) * u64(max_kv) > max_int
		|| u64(positions) * width * sizeof(f32) > model.options.max_cache_bytes {
		return error('bidirectional embedding workspace exceeds the context cache budget')
	}
	mut context := model.new_inference_context(positions,
		loras:          options.loras
		control_vector: options.control_vector
	)!
	defer { context.close() }
	mut backend := context.backend
	$if macos {
		// The pinned Apple BLAS backend keeps float activations for batches of 32 or more rows.
		if positions >= 32 && backend.projector is CpuProjector {
			backend.q8_activation_mode = .unrounded
		}
	}
	activations := lora_activations(backend.loras, tokens)
	mut selections := [][]LoraSelection{len: positions}
	mut hidden := [][]f32{len: positions}
	mut layer_inputs := [][]f32{len: if encoder.layer_width > 0 { positions } else { 0 }}
	mut media_index := 0
	for position, id in tokens {
		backend.activate_loras(activations, position)
		selections[position] = backend.loras
		row := if id >= 0 {
			mut embedding := backend.embedding(model.embedding, id)!
			float32.scal_unitary(c.gemma.embedding_scale, mut embedding)
			embedding
		} else {
			embedding := media_rows[media_index].clone()
			media_index++
			embedding
		}
		hidden[position] = row
		if encoder.layer_width > 0 {
			layer_inputs[position] = model.gemma2_encoder.project_inputs(row, c, mut backend)!
		}
	}
	mut queries := [][]f32{len: positions}
	mut keys := []f32{len: positions * max_kv}
	mut values := []f32{len: keys.len}
	norm_options := RmsNormOptions{ round_variance: true }
	for index, layer in model.layers {
		shape := c.encoder_attention(index)
		local := c.gemma.sliding_layers[index]
		base := if local { c.gemma.local_rope_base } else { c.rope_base }
		factor := if local { c.gemma.local_rope_factor } else { c.rope_factor }
		// Each layer needs every token's keys and values before attending.
		for position, row in hidden {
			backend.loras = selections[position]
			normed := rms_norm(row, layer.attn_norm, c.epsilon, norm_options)
			cosine, sine := ggml_rope_angles(shape.rope_width, base, factor, position)
			q, k, mut v, _ := layer.attention.positioned_qkv(normed, shape, cosine, sine, mut backend)!
			if encoder.layer_width > 0 {
				normalize_attention_values(mut v, shape)
			}
			queries[position] = q
			start := position * shape.kv_size
			copy(mut keys[start..start + shape.kv_size], k)
			copy(mut values[start..start + shape.kv_size], v)
		}
		for position, mut row in hidden {
			backend.loras = selections[position]
			first, end := if local {
				symmetric_attention_bounds(position, positions, layer.window)
			} else {
				0, positions
			}
			start := first * shape.kv_size
			limit := end * shape.kv_size
			attended := attention(queries[position], keys[start..limit], values[start..limit], shape,
				end - first - 1)
			projected := backend.project(layer.attention.wo, attended)!
			input := if encoder.layer_width > 0 {
				offset := index * encoder.layer_width
				layer_inputs[position][offset..offset + encoder.layer_width]
			} else {
				[]f32{}
			}
			layer.finish(mut row, projected, c, index, norm_options, input, [], mut backend)!
		}
	}
	return model.pool_bidirectional(hidden, pooling, options.normalization, selections, mut backend)
}

fn (model &Model) pool_bidirectional(hidden [][]f32, pooling EmbeddingPooling, normalization int, selections [][]LoraSelection, mut backend ProjectorHandle) ![][]f32 {
	c := model.config
	first := if pooling == .last { hidden.len - 1 } else { 0 }
	end := if pooling == .cls { 1 } else { hidden.len }
	output_width := if !isnil(model.gemma2_encoder.output) {
		c.embedding_gemma2.output_width
	} else {
		c.dim
	}
	mut rows := [][]f32{cap: if pooling == .none { hidden.len } else { 1 }}
	mut sum := []f64{len: if pooling == .mean { output_width } else { 0 }}
	for position in first .. end {
		mut row := rms_norm(hidden[position], model.norm, c.epsilon, round_variance: true)
		backend.loras = selections[position]
		if !isnil(model.gemma2_encoder.output) {
			row = backend.project(model.gemma2_encoder.output, row)!
		}
		if pooling == .mean {
			for i, value in row {
				sum[i] += value
			}
		} else {
			rows << model.embedding_head.project(mut row, normalization, mut backend)!
		}
	}
	if pooling == .mean {
		mut mean := []f32{len: output_width, init: f32(sum[index] / hidden.len)}
		backend.loras = selections.last()
		rows << model.embedding_head.project(mut mean, normalization, mut backend)!
	}
	return rows
}

fn (head EmbeddingHead) project(mut row []f32, normalization int, mut backend ProjectorHandle) ![]f32 {
	if !isnil(head.first) {
		row = backend.project(head.first, row)!
	}
	if !isnil(head.second) {
		row = backend.project(head.second, row)!
	}
	normalize_embedding(mut row, normalization)
	return row
}
