module engine

import vsl.blas
import vsl.float.float32

@[params]
struct ProjectionOptions {
	q8_1 ?Q8Activations
}

interface Projector {
mut:
	project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32
	close()
}

enum Q8ActivationMode {
	unrounded
	rounded
	opencl_integer
}

struct ForwardScratch {
mut:
	x              []f32
	normed         []f32
	q              []f32
	k              []f32
	v              []f32
	qkv            []f32
	attended       []f32
	scores         []f32
	attn_out       []f32
	gate           []f32
	up             []f32
	ffn_out        []f32
	logits         []f32
	cosine         []f32
	sine           []f32
	q8_row         Q8Row
	q8_k_row       Q8KRow
	moe_logits     []f32
	moe_expert     []f32
	moe_shared     []f32
	device_attn_in []u32
	// Batched prefill scratch matrices (row-major [batch x width]).
	batch_x        []f32
	batch_normed   []f32
	batch_q        []f32
	batch_k        []f32
	batch_v        []f32
	batch_qkv      []f32
	batch_attended []f32
	batch_attn_out []f32
	batch_gate     []f32
	batch_up       []f32
	batch_ffn_out  []f32
	batch_cos      []f32
	batch_sin      []f32
	batch_q8_k     []Q8KRow
}

@[inline]
fn ensure_f32_buf(mut buf []f32, size int) {
	if buf.len != size {
		buf = []f32{len: size}
	}
}

@[inline]
fn ensure_f32_cap(mut buf []f32, min_size int) {
	if buf.len < min_size {
		buf = []f32{len: min_size}
	}
}

@[heap]
struct ProjectorHandle {
	round_q4_0 bool
	round_q5_0 bool
	plan       ?OffloadPlan
	pool       &ProjectionPool = unsafe { nil }
	threads    int
mut:
	q8_activation_mode Q8ActivationMode
	loras              []LoraSelection
	control_vector     &ControlVector = unsafe { nil }
	projector          ProjectionDevice
	gpu_rows           map[string]int
	expert_cache       ExpertCache
	scratch            ForwardScratch
}

fn (mut model Model) new_projector_handle(options ContextOptions, cache_bytes u64, positions int) !&ProjectorHandle {
	loras := model.resolve_loras(options.loras)!
	model.validate_control_vector(options.control_vector)!
	mut plan := ?OffloadPlan(none)
	pool := if model.options.backend == .opencl {
		&ProjectionPool(unsafe { nil })
	} else {
		model.ensure_projection_pool()
	}
	projector := if isnil(model.offload) {
		new_projector_with_pool(model.options.backend, pool, model.options.threads)!
	} else {
		device, placement := model.offload.acquire_context(positions)!
		plan = placement
		model.offload.report(model.arch, &placement, cache_bytes, model.options.host_kv_type)
		device
	}
	return &ProjectorHandle{
		plan:               plan
		pool:               pool
		threads:            model.options.threads
		expert_cache:       ExpertCache{ dynamic: model.options.dynamic_experts }
		q8_activation_mode: if model.config.gemma.embedding_scale > 0 {
			.opencl_integer
		} else if model.arch == 'qwen3vl' {
			// Keep reconstructed GPU activations for the pinned Qwen3-VL image replay.
			.rounded
		} else if model.arch in ['ernie4_5', 'gptneox'] {
			.rounded
		} else {
			.unrounded
		}
		round_q4_0:         model.arch in ['gemma', 'gemma2', 'gptneox']
			|| (model.arch == 'gemma4' && model.config.expert_count > 0)
		round_q5_0:         model.arch == 'gptneox'
		projector:          projector
		loras:              loras
		control_vector:     options.control_vector
	}
}

fn (mut handle ProjectorHandle) project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	mut output := handle.project_weight(weight, input, options)!
	for selection in handle.loras {
		pair := selection.adapter.weights[weight.name] or { continue }
		delta := if weight.name == 'token_embd.weight' {
			// The tied classifier uses the transpose of the embedding update.
			latent := transpose_projection(pair.b[0], input)
			handle.project_weight(pair.a[0], latent)!
		} else {
			latent := handle.project_weight(pair.a[weight.expert], input)!
			handle.project_weight(pair.b[weight.expert], latent)!
		}
		float32.axpy_unitary(selection.weight_scale(pair.rank), delta, mut output)
	}
	return output
}

fn (mut handle ProjectorHandle) project_weight(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	mut output := handle.project_unscaled(weight, input, options)!
	weight.apply_scales(mut output)
	return output
}

fn (mut handle ProjectorHandle) project_unscaled(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	if plan := handle.plan {
		if handle.expert_cache.dynamic && weight.name.ends_with('_exps.weight') {
			if slot := handle.expert_cache.resident(weight) {
				return handle.project_on(mut handle.projector, slot, input, options)
			}
			mut cpu := CpuProjector{}
			return handle.project_on(mut cpu, weight, input, options)
		}
		if !plan.uses_gpu(weight) {
			mut cpu := CpuProjector{}
			return handle.project_on(mut cpu, weight, input, options)
		}
	}
	return handle.project_on(mut handle.projector, weight, input, options)
}

fn (handle &ProjectorHandle) project_on(mut projector ProjectionDevice, weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	if options.q8_1 != none {
		return projector.project(weight, input, options)
	}
	if weight.kind in [.q4_1, .q5_1] {
		if quantized := quantize_q8_32_activations(input, true) {
			return projector.project(weight, input, q8_1: quantized)
		}
	}
	if (weight.kind == .q8_0 && handle.q8_activation_mode != .unrounded)
		|| (weight.kind == .q4_0 && handle.round_q4_0)
		|| (weight.kind == .q5_0 && handle.round_q5_0) {
		weight.check_input(input)!
		if quantized := quantize_q8_0_activations(input) {
			if mut projector is CpuProjector {
				return project_with_q8_0(weight, quantized)
			}
			$if opencl ? {
				if weight.kind == .q8_0 && handle.q8_activation_mode == .opencl_integer {
					if mut projector is OpenClProjector {
						return projector.project_q8_0(weight, quantized)
					}
				}
			}
			return projector.project(weight, expand_q8_activations(quantized, quant_block_size))
		}
	}
	if mut projector is CpuProjector
		&& (weight.kind.uses_compact_block() || weight.kind.is_ternary() || weight.kind.uses_iq_codebook()
			|| weight.kind in [.q2_k, .q3_k, .iq4_nl, .iq4_xs]) {
		weight.check_input(input)!
		if quantized := quantize_projection_input(weight.kind, input) {
			if weight.kind.uses_iq_codebook() {
				return project_iq(weight, quantized)
			}
			if weight.kind.is_ternary() {
				return project_ternary(weight, quantized)
			}
			if weight.kind.uses_compact_block() {
				return project_compact(weight, quantized)
			}
			if weight.kind in [.iq4_nl, .iq4_xs] {
				return project_iq4(weight, quantized)
			}
			return project_small_k(weight, quantized)
		}
		return projector.project(weight, input)
	}
	return projector.project(weight, projection_activations(weight.kind, input))
}

fn (mut handle ProjectorHandle) project_into(weight &WeightMatrix, input []f32, mut output []f32) ! {
	if handle.plan == none && handle.loras.len == 0 && handle.projector is CpuProjector {
		weight.check_input(input)!
		if !weight.kind.is_quantized() {
			project_f32_into_pool(weight.dense.data.data, weight.rows, weight.cols, input, mut output,
				handle.pool, handle.threads)!
			if weight.scales.len > 0 {
				weight.apply_scales(mut output)
			}
			return
		}
		if (weight.kind == .q4_0 && handle.round_q4_0)
			|| (weight.kind == .q8_0 && handle.q8_activation_mode != .unrounded) {
			if quantize_row_q8_0_into(input, mut handle.scratch.q8_row) {
				project_q8_row_into(weight, &handle.scratch.q8_row, mut output, handle.pool,
					handle.threads)!
				if weight.scales.len > 0 {
					weight.apply_scales(mut output)
				}
				return
			}
		}
		if (weight.kind == .q4_0 && !handle.round_q4_0)
			|| (weight.kind == .q8_0 && handle.q8_activation_mode == .unrounded) {
			project_quantized_with_pool(weight.packed, weight.kind, input, mut output, handle.pool,
				handle.threads)!
			if weight.scales.len > 0 {
				weight.apply_scales(mut output)
			}
			return
		}
		if weight.kind in [.q4_k, .q5_k, .q6_k] {
			if quantize_row_q8_k_into(input, mut handle.scratch.q8_k_row) {
				project_q8_k_row_into(weight, &handle.scratch.q8_k_row, mut output, handle.pool,
					handle.threads)!
				if weight.scales.len > 0 {
					weight.apply_scales(mut output)
				}
				return
			}
			activations := projection_activations(weight.kind, input)
			project_quantized_with_pool(weight.packed, weight.kind, activations, mut output,
				handle.pool, handle.threads)!
			if weight.scales.len > 0 {
				weight.apply_scales(mut output)
			}
			return
		}
	}
	res := handle.project(weight, input)!
	unsafe {
		C.memcpy(output.data, res.data, uint(weight.rows) * sizeof(f32))
	}
}

fn (mut handle ProjectorHandle) project_batch_into(weight &WeightMatrix, inputs []f32, batch int, mut outputs []f32) ! {
	if batch <= 0 {
		return
	}
	if batch == 1 {
		mut out0 := unsafe { outputs[..weight.rows] }
		handle.project_into(weight, unsafe { inputs[..weight.cols] }, mut out0)!
		return
	}
	if handle.plan == none && handle.loras.len == 0 && handle.projector is CpuProjector {
		if !weight.kind.is_quantized() {
			project_f32_batch_into_pool(weight.dense.data.data, weight.rows, weight.cols, inputs,
				batch, mut outputs, handle.pool, handle.threads)!
			if weight.scales.len > 0 {
				for t in 0 .. batch {
					mut row_out := unsafe { outputs[t * weight.rows..(t + 1) * weight.rows] }
					weight.apply_scales(mut row_out)
				}
			}
			return
		}
		if (weight.kind == .q4_0 && !handle.round_q4_0)
			|| (weight.kind == .q8_0 && handle.q8_activation_mode == .unrounded) {
			project_quantized_batch_into_pool(weight, inputs, batch, mut outputs, handle.pool,
				handle.threads)!
			if weight.scales.len > 0 {
				for t in 0 .. batch {
					mut row_out := unsafe { outputs[t * weight.rows..(t + 1) * weight.rows] }
					weight.apply_scales(mut row_out)
				}
			}
			return
		}
		if weight.kind in [.q4_k, .q5_k, .q6_k] && weight.cols % 256 == 0 {
			if handle.scratch.batch_q8_k.len < batch {
				handle.scratch.batch_q8_k = []Q8KRow{len: batch}
			}
			mut all_ok := true
			for t in 0 .. batch {
				row_in := unsafe { inputs[t * weight.cols..(t + 1) * weight.cols] }
				if !quantize_row_q8_k_into(row_in, mut handle.scratch.batch_q8_k[t]) {
					all_ok = false
					break
				}
			}
			if all_ok {
				project_q8_k_batch_into_pool(weight, handle.scratch.batch_q8_k[..batch], batch,
					mut outputs, handle.pool, handle.threads)!
				if weight.scales.len > 0 {
					for t in 0 .. batch {
						mut row_out := unsafe { outputs[t * weight.rows..(t + 1) * weight.rows] }
						weight.apply_scales(mut row_out)
					}
				}
				return
			}
		}
	}
	for t in 0 .. batch {
		row_in := unsafe { inputs[t * weight.cols..(t + 1) * weight.cols] }
		mut row_out := unsafe { outputs[t * weight.rows..(t + 1) * weight.rows] }
		handle.project_into(weight, row_in, mut row_out)!
	}
}

fn (mut handle ProjectorHandle) embedding_into(weight &WeightMatrix, token int, mut output []f32) ! {
	weight.row_into(token, mut output)
	for selection in handle.loras {
		pair := selection.adapter.weights[weight.name] or { continue }
		delta := handle.project_weight(pair.b[0], pair.a[0].row(token))!
		simd_axpy_in_place(selection.weight_scale(pair.rank), delta, mut output)
	}
}

fn (mut handle ProjectorHandle) embedding(weight &WeightMatrix, token int) ![]f32 {
	mut output := weight.row(token)
	for selection in handle.loras {
		pair := selection.adapter.weights[weight.name] or { continue }
		delta := handle.project_weight(pair.b[0], pair.a[0].row(token))!
		simd_axpy_in_place(selection.weight_scale(pair.rank), delta, mut output)
	}
	return output
}

fn (mut handle ProjectorHandle) close() {
	handle.projector.close()
	handle.expert_cache.by_tensor.clear()
	handle.control_vector = unsafe { nil }
}

fn transpose_projection(weight &WeightMatrix, input []f32) []f32 {
	mut output := []f32{len: weight.cols}
	if weight.kind.is_quantized() {
		for i, value in input {
			float32.axpy_unitary(value, weight.row(i), mut output)
		}
	} else {
		blas.sgemv(.trans, weight.rows, weight.cols, 1, weight.dense.data.data, weight.cols,
			input, 1, 0, mut output, 1)
	}
	return output
}

pub enum Backend {
	cpu
	gpu
	vulkan
	cuda
	metal
	opencl
}

pub fn parse_backend(value string) !Backend {
	return match value {
		'cpu' { .cpu }
		'vulkan' { .vulkan }
		'cuda' { .cuda }
		'metal' { .metal }
		'opencl' { .opencl }
		else { error('--backend must be cpu, vulkan, cuda, metal, or opencl') }
	}
}

fn new_projector(backend Backend) !ProjectionDevice {
	return new_projector_with_pool(backend, unsafe { nil }, 0)
}

fn new_projector_with_pool(backend Backend, pool &ProjectionPool, threads int) !ProjectionDevice {
	match backend {
		.cpu { return CpuProjector{ pool: pool, threads: threads } }
		.vulkan { return new_vulkan_projector() }
		.cuda { return new_cuda_projector() }
		.opencl { return new_opencl_projector(false) }
		.metal {
			$if macos && metal ? {
				return new_metal_projector()
			} $else {
				return error('--backend metal requires a macOS build with -d metal')
			}
		}
		.gpu {
			$if vulkan ? {
				return new_vulkan_projector()
			} $else $if cuda_driver ? {
				return new_cuda_projector()
			} $else $if macos && metal ? {
				return new_metal_projector()
			} $else $if opencl ? {
				return new_opencl_projector(true)
			} $else {
				return error('--gpu requires a build with -d vulkan, -d cuda_driver, -d metal, or -d opencl')
			}
		}
	}
}

struct CpuProjector {
	pool    &ProjectionPool = unsafe { nil }
	threads int
}

fn (backend &CpuProjector) device_memory() !DeviceMemory {
	return DeviceMemory{}
}

fn (mut backend CpuProjector) prepare(_ &OffloadPlan, _ []&WeightMatrix) ! {}

fn (mut backend CpuProjector) project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	weight.check_input(input)!
	if quantized := options.q8_1 {
		return project_affine_q8_1(weight, quantized)
	}
	if weight.kind.is_quantized() {
		mut output := []f32{len: weight.rows}
		project_quantized_with_pool(weight.packed, weight.kind, input, mut output, backend.pool,
			backend.threads)!
		return output
	}
	mut output := []f32{len: weight.rows}
	project_f32_into_pool(weight.dense.data.data, weight.rows, weight.cols, input, mut output,
		backend.pool, backend.threads)!
	return output
}

fn (mut backend CpuProjector) close() {}
