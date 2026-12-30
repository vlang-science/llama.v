module engine

import math
import vsl.float.float32

type FeedForward = DenseFfn | GeluFfn | Gemma4Moe | MoeFfn | UngatedFfn

struct DenseFfn {
	gate         &WeightMatrix = unsafe { nil }
	down         &WeightMatrix = unsafe { nil }
	up           &WeightMatrix = unsafe { nil }
	use_gelu     bool
	sub_norm     []f32
	sub_norm_eps f32
}

struct MoeFfn {
	shared      DenseFfn
	shared_gate []f32
	router      &WeightMatrix = unsafe { nil }
	experts     []DenseFfn
}

fn load_feed_forward(g &Gguf, prefix string, c Config) !FeedForward {
	if c.expert_count == 0 {
		return load_dense_ffn(g, prefix, c)!
	}
	router := g.matrix(prefix + 'ffn_gate_inp.weight', c.expert_count, c.dim)!
	gate := g.expert_matrices(prefix + 'ffn_gate_exps.weight', c.hidden, c.dim, c.expert_count)!
	down := g.expert_matrices(prefix + 'ffn_down_exps.weight', c.dim, c.hidden, c.expert_count)!
	up := g.expert_matrices(prefix + 'ffn_up_exps.weight', c.hidden, c.dim, c.expert_count)!
	mut experts := []DenseFfn{cap: c.expert_count}
	for i in 0 .. c.expert_count {
		experts << DenseFfn{ gate: gate[i], down: down[i], up: up[i] }
	}
	if c.shared_hidden > 0 {
		return MoeFfn{
			router:      router
			experts:     experts
			shared_gate: g.vector(prefix + 'ffn_gate_inp_shexp.weight', c.dim)!
			shared:      DenseFfn{
				gate: g.matrix(prefix + 'ffn_gate_shexp.weight', c.shared_hidden, c.dim)!
				up:   g.matrix(prefix + 'ffn_up_shexp.weight', c.shared_hidden, c.dim)!
				down: g.matrix(prefix + 'ffn_down_shexp.weight', c.dim, c.shared_hidden)!
			}
		}
	}
	return MoeFfn{ router: router, experts: experts }
}

fn load_dense_ffn(g &Gguf, prefix string, c Config) !DenseFfn {
	fused := c.phi3 || c.fused_ffn
	up_rows := if fused { 2 * c.hidden } else { c.hidden }
	return DenseFfn{
		gate:         if fused {
			unsafe { nil }
		} else {
			g.matrix(prefix + 'ffn_gate.weight', c.hidden, c.dim)!
		}
		down:         g.matrix(prefix + 'ffn_down.weight', c.dim, c.hidden)!
		up:           g.matrix(prefix + 'ffn_up.weight', up_rows, c.dim)!
		use_gelu:     c.gemma.embedding_scale > 0
		sub_norm:     if c.bitnet {
			g.vector(prefix + 'ffn_sub_norm.weight', c.hidden)!
		} else {
			[]f32{}
		}
		sub_norm_eps: c.epsilon
	}
}

@[direct_array_access]
fn (ffn &DenseFfn) project(input []f32, mut backend Projector) ![]f32 {
	mut gate, up := if isnil(ffn.gate) {
		// Fused gate/up matrices store the gate rows first.
		fused := backend.project(ffn.up, input)!
		width := ffn.down.cols
		fused[..width], fused[width..]
	} else {
		backend.project(ffn.gate, input)!, backend.project(ffn.up, input)!
	}
	if ffn.use_gelu {
		for i, value in gate {
			gate[i] = gelu_with_half_rounding(value) * up[i]
		}
	} else {
		silu_fused_mul_in_place(mut gate, up)
	}
	if ffn.sub_norm.len > 0 {
		gate = rms_norm(gate, ffn.sub_norm, ffn.sub_norm_eps, round_variance: true)
	}
	return backend.project(ffn.down, gate)
}

@[direct_array_access]
fn (ffn &DenseFfn) project_into(input []f32, mut backend ProjectorHandle, mut out []f32) ! {
	width := ffn.down.cols
	if isnil(ffn.gate) {
		ensure_f32_buf(mut backend.scratch.up, 2 * width)
		mut fused := unsafe { backend.scratch.up }
		backend.project_into(ffn.up, input, mut fused)!
		mut gate := unsafe { fused[..width] }
		up := unsafe { fused[width..] }
		if ffn.use_gelu {
			for i in 0 .. width {
				gate[i] = gelu_with_half_rounding(gate[i]) * up[i]
			}
		} else {
			silu_fused_mul_in_place(mut gate, up)
		}
		if ffn.sub_norm.len > 0 {
			ensure_f32_buf(mut backend.scratch.gate, width)
			mut normed := unsafe { backend.scratch.gate }
			rms_norm_into(gate, ffn.sub_norm, ffn.sub_norm_eps, RmsNormOptions{
				round_variance: true
			}, mut normed)
			backend.project_into(ffn.down, normed, mut out)!
			return
		}
		backend.project_into(ffn.down, gate, mut out)!
		return
	}
	ensure_f32_buf(mut backend.scratch.gate, width)
	ensure_f32_buf(mut backend.scratch.up, width)
	mut gate := unsafe { backend.scratch.gate }
	mut up := unsafe { backend.scratch.up }
	backend.project_into(ffn.gate, input, mut gate)!
	backend.project_into(ffn.up, input, mut up)!
	if ffn.use_gelu {
		for i in 0 .. width {
			gate[i] = gelu_with_half_rounding(gate[i]) * up[i]
		}
	} else {
		silu_fused_mul_in_place(mut gate, up)
	}
	if ffn.sub_norm.len > 0 {
		rms_norm_into(gate, ffn.sub_norm, ffn.sub_norm_eps, RmsNormOptions{
			round_variance: true
		}, mut up)
		backend.project_into(ffn.down, up, mut out)!
		return
	}
	backend.project_into(ffn.down, gate, mut out)!
}

struct ExpertRoute {
	id int
mut:
	weight f32
}

fn route_experts(logits []f32, count int) ![]ExpertRoute {
	mut ranked := []ExpertRoute{cap: logits.len}
	for i, logit in logits {
		if math.is_nan(logit) || math.is_inf(logit, 0) {
			return error('MoE router produced non-finite logits')
		}
		ranked << ExpertRoute{ id: i, weight: logit }
	}
	// Softmax preserves rank. Normalizing only the selected logits gives the
	// same weights as softmax over all experts followed by renormalization.
	ranked.sort_with_compare(fn (a &ExpertRoute, b &ExpertRoute) int {
		if a.weight == b.weight {
			return a.id - b.id
		}
		return if a.weight > b.weight { -1 } else { 1 }
	})
	maximum := ranked[0].weight
	mut total := f32(0)
	for i in 0 .. count {
		ranked[i].weight = f32(math.exp(f64(ranked[i].weight) - maximum))
		total += ranked[i].weight
	}
	for i in 0 .. count {
		ranked[i].weight /= total
	}
	return ranked[..count]
}

fn (ffn &MoeFfn) project_into(input []f32, c Config, mut backend ProjectorHandle, mut out []f32) ! {
	ensure_f32_buf(mut backend.scratch.moe_logits, ffn.router.rows)
	mut logits := unsafe { backend.scratch.moe_logits }
	backend.project_into(ffn.router, input, mut logits)!
	routes := route_experts(logits, c.experts_used)!
	backend.route_experts(ffn.experts, routes)!
	unsafe {
		C.memset(out.data, 0, uint(out.len) * sizeof(f32))
	}
	ensure_f32_buf(mut backend.scratch.moe_expert, out.len)
	mut expert_out := unsafe { backend.scratch.moe_expert }
	for route in routes {
		ffn.experts[route.id].project_into(input, mut backend, mut expert_out)!
		weight := route.weight * c.expert_scale
		simd_axpy_in_place(weight, expert_out, mut out)
	}
	if ffn.shared_gate.len > 0 {
		gate := sigmoid(simd_dot_f32(unsafe { &f32(input.data) }, unsafe { &f32(ffn.shared_gate.data) },
			input.len))
		ensure_f32_buf(mut backend.scratch.moe_shared, out.len)
		mut shared_out := unsafe { backend.scratch.moe_shared }
		ffn.shared.project_into(input, mut backend, mut shared_out)!
		simd_axpy_in_place(gate, shared_out, mut out)
	}
}

fn (ffn &MoeFfn) project(input []f32, c Config, mut backend Projector) ![]f32 {
	logits := backend.project(ffn.router, input)!
	mut output := ffn.project_experts(input, logits, c, mut backend)!
	if ffn.shared_gate.len > 0 {
		gate := sigmoid(float32.dot_unitary(input, ffn.shared_gate))
		shared := ffn.shared.project(input, mut backend)!
		float32.axpy_unitary(gate, shared, mut output)
	}
	return output
}

fn (ffn &MoeFfn) project_experts(input []f32, logits []f32, c Config, mut backend Projector) ![]f32 {
	routes := route_experts(logits, c.experts_used)!
	if mut backend is ProjectorHandle {
		backend.route_experts(ffn.experts, routes)!
	}
	mut result := []f32{len: input.len}
	for route in routes {
		values := ffn.experts[route.id].project(input, mut backend)!
		weight := route.weight * c.expert_scale
		float32.axpy_unitary(weight, values, mut result)
	}
	return result
}
