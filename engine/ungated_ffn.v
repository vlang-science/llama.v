module engine

import math

struct XieluParameters {
	alpha_n f32
	alpha_p f32
	beta    f32
	epsilon f32
}

struct UngatedFfn {
	up    &WeightMatrix
	down  &WeightMatrix
	xielu ?XieluParameters
}

fn load_ungated_feed_forward(g &Gguf, prefix string, c Config, xielu ?XieluParameters) !FeedForward {
	return UngatedFfn{
		up:    g.matrix(prefix + 'ffn_up.weight', c.hidden, c.dim)!
		down:  g.matrix(prefix + 'ffn_down.weight', c.dim, c.hidden)!
		xielu: xielu
	}
}

fn (ffn &UngatedFfn) project(input []f32, mut backend Projector) ![]f32 {
	mut hidden := backend.project(ffn.up, input)!
	if xielu := ffn.xielu {
		for i, x in hidden {
			hidden[i] = if x > 0 {
				xielu.alpha_p * x * x + xielu.beta * x
			} else {
				(f32(math.expm1(f64(math.min(x, xielu.epsilon)))) - x) * xielu.alpha_n +
					xielu.beta * x
			}
		}
	} else {
		for i, x in hidden {
			positive := math.max(f32(0), x)
			hidden[i] = positive * positive
		}
	}
	return backend.project(ffn.down, hidden)
}

fn xielu_parameter(g &Gguf, key string, layers int) ![]f32 {
	value := g.meta[key] or { return error('missing GGUF metadata: ${key}') }
	values := match value {
		f32 { []f32{len: layers, init: value} }
		[]f32 { value }
		else { return error('invalid GGUF metadata type: ${key}') }
	}
	if values.len != layers || values.any(math.is_nan(it) || math.is_inf(it, 0)) {
		return error('invalid activation values for ${key}')
	}
	return values
}

fn read_xielu_layers(g &Gguf, layers int) ![]XieluParameters {
	alpha_n := xielu_parameter(g, 'xielu.alpha_n', layers)!
	alpha_p := xielu_parameter(g, 'xielu.alpha_p', layers)!
	beta := xielu_parameter(g, 'xielu.beta', layers)!
	epsilon := xielu_parameter(g, 'xielu.eps', layers)!
	return []XieluParameters{len: layers, init: XieluParameters{
		alpha_n: beta[index] + xielu_softplus(alpha_n[index])
		alpha_p: xielu_softplus(alpha_p[index])
		beta:    beta[index]
		epsilon: epsilon[index]
	}}
}

fn xielu_softplus(value f32) f32 {
	return math.max(value, 0) + f32(math.log1p(math.exp(-math.abs(value))))
}
