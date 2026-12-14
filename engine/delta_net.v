module engine

import math

struct DeltaConfig {
	interval    int
	kernel      int
	head_size   int
	key_heads   int
	value_heads int
}

fn read_delta_config(g &Gguf, arch string) !DeltaConfig {
	interval := g.optional[u32]('${arch}.full_attention_interval', 4)!
	kernel := g.value[u32]('${arch}.ssm.conv_kernel')!
	head_size := g.value[u32]('${arch}.ssm.state_size')!
	key_heads := g.value[u32]('${arch}.ssm.group_count')!
	value_heads := g.value[u32]('${arch}.ssm.time_step_rank')!
	inner := g.value[u32]('${arch}.ssm.inner_size')!
	if interval == 0 || interval > 128 || kernel < 2 || kernel > 32 || head_size == 0
		|| head_size > 256 || key_heads == 0 || value_heads == 0 || value_heads > 128
		|| value_heads % key_heads != 0 || head_size * value_heads != inner {
		return error('unsupported Qwen3.5 Gated DeltaNet dimensions')
	}
	return DeltaConfig{ interval: int(interval), kernel: int(kernel), head_size: int(head_size), key_heads: int(key_heads), value_heads: int(value_heads) }
}

fn (c DeltaConfig) recurrent(index int) bool {
	return c.interval > 0 && (index + 1) % c.interval != 0
}

fn (c DeltaConfig) channels() int {
	return c.head_size * (2 * c.key_heads + c.value_heads)
}

fn (c DeltaConfig) history_size() int {
	return c.channels() * (c.kernel - 1)
}

fn (c DeltaConfig) memory_size() int {
	return c.head_size * c.head_size * c.value_heads
}

fn (c DeltaConfig) rollback_width() int {
	return c.channels() + 2 * c.value_heads
}

struct DeltaLayer {
	qkv   &WeightMatrix = unsafe { nil }
	gate  &WeightMatrix = unsafe { nil }
	alpha &WeightMatrix = unsafe { nil }
	beta  &WeightMatrix = unsafe { nil }
	out   &WeightMatrix = unsafe { nil }
	conv  []f32
	norm  []f32
	dt    []f32
	a     []f32
}

fn load_delta_layer(g &Gguf, prefix string, dim int, c DeltaConfig) !&DeltaLayer {
	inner := c.head_size * c.value_heads
	channels := c.channels()
	info := g.tensor_info(prefix + 'ssm_conv1d.weight', [c.kernel, channels])!
	mut conv := []f32{len: c.kernel * channels}
	decode_weights(info.bytes(0, info.size)!, info.kind, mut conv)
	return &DeltaLayer{
		qkv:   g.matrix(prefix + 'attn_qkv.weight', channels, dim)!
		gate:  g.matrix(prefix + 'attn_gate.weight', inner, dim)!
		alpha: g.matrix(prefix + 'ssm_alpha.weight', c.value_heads, dim)!
		beta:  g.matrix(prefix + 'ssm_beta.weight', c.value_heads, dim)!
		out:   g.matrix(prefix + 'ssm_out.weight', dim, inner)!
		conv:  conv
		norm:  g.vector(prefix + 'ssm_norm.weight', c.head_size)!
		dt:    g.vector(prefix + 'ssm_dt.bias', c.value_heads)!
		a:     g.vector(prefix + 'ssm_a', c.value_heads)!
	}
}

fn sigmoid(value f32) f32 {
	return 1 / f32(1 + math.exp(-f64(value)))
}

fn l2_norm_heads(mut values []f32, width int, epsilon f32, scale f32) {
	for start := 0; start < values.len; start += width {
		factor := rms_scale(unsafe { values[start..start + width] }, epsilon / f32(width)) * scale
		for i in start .. start + width {
			values[i] *= factor
		}
	}
}

@[direct_array_access]
fn depthwise_convolve(mut values []f32, weights []f32, kernel int, mut history []f32) {
	for channel, value in values {
		conv := channel * kernel
		past := channel * (kernel - 1)
		mut sum := f32(0)
		for tap in 0 .. kernel - 1 {
			sum += weights[conv + tap] * history[past + tap]
		}
		for tap in 0 .. kernel - 2 {
			history[past + tap] = history[past + tap + 1]
		}
		history[past + kernel - 2] = value
		sum += weights[conv + kernel - 1] * value
		values[channel] = sum
	}
}

// State is indexed by key dimension, then value dimension for each head.
@[direct_array_access]
fn delta_step(query []f32, key []f32, value []f32, decay f32, beta f32, mut state []f32, mut out []f32) {
	width := value.len
	for i, element in key {
		row := i * width
		for j in 0 .. width {
			state[row + j] *= decay
			out[j] += state[row + j] * element
		}
	}
	mut update := []f32{len: width}
	for j in 0 .. width {
		update[j] = beta * (value[j] - out[j])
		out[j] = 0
	}
	for i, element in key {
		row := i * width
		for j in 0 .. width {
			state[row + j] += element * update[j]
			out[j] += state[row + j] * query[i]
		}
	}
}

fn (layer &DeltaLayer) project(input []f32, c DeltaConfig, epsilon f32, mut state LayerState, mut backend Projector, mut replay []f32) ![]f32 {
	mut mixed := backend.project(layer.qkv, input)!
	gate := backend.project(layer.gate, input)!
	alpha := backend.project(layer.alpha, input)!
	beta := backend.project(layer.beta, input)!
	if replay.len > 0 {
		alpha_end := mixed.len + alpha.len
		mut mixed_row := unsafe { replay[..mixed.len] }
		mut alpha_row := unsafe { replay[mixed.len..alpha_end] }
		mut beta_row := unsafe { replay[alpha_end..] }
		copy(mut mixed_row, mixed)
		copy(mut alpha_row, alpha)
		copy(mut beta_row, beta)
	}
	mut output := layer.advance_recurrence(mut mixed, alpha, beta, c, epsilon, mut state)
	rms_norm_heads(mut output, layer.norm, epsilon)
	for i, value_gate in gate {
		output[i] *= value_gate * sigmoid(value_gate)
	}
	return backend.project(layer.out, output)
}

fn (layer &DeltaLayer) advance_recurrence(mut mixed []f32, alpha []f32, beta []f32, c DeltaConfig, epsilon f32, mut state LayerState) []f32 {
	depthwise_convolve(mut mixed, layer.conv, c.kernel, mut state.history)
	for i, value in mixed {
		mixed[i] = value * sigmoid(value)
	}
	width := c.head_size
	keys_end := width * c.key_heads
	mut query := unsafe { mixed[..keys_end] }
	mut key := unsafe { mixed[keys_end..2 * keys_end] }
	value := unsafe { mixed[2 * keys_end..] }
	inv_width := f32(1.0 / math.sqrt(width))
	l2_norm_heads(mut query, width, epsilon, inv_width * inv_width)
	l2_norm_heads(mut key, width, epsilon, inv_width)
	mut output := []f32{len: value.len}
	for head in 0 .. c.value_heads {
		// GGUF conversion tiles the value heads to match the repeated Q and K.
		q_index := (head % c.key_heads) * width
		start := head * width
		mem_start := start * width
		dt := f64(alpha[head]) + layer.dt[head]
		softplus := if dt > 20 { dt } else { math.log1p(math.exp(dt)) }
		decay := f32(math.exp(f64(layer.a[head]) * softplus))
		mut memory := unsafe { state.memory[mem_start..mem_start + width * width] }
		mut out_head := unsafe { output[start..start + width] }
		delta_step(unsafe { query[q_index..q_index + width] }, unsafe { key[q_index..q_index + width] },
			unsafe { value[start..start + width] }, decay, sigmoid(beta[head]), mut memory,
			mut out_head)
	}
	return output
}
