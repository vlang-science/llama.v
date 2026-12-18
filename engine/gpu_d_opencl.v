module engine

import dl

const opencl_shader = $embed_file('../shaders/opencl_matvec.cl')
const opencl_gguf_matvec = $embed_file('../shaders/gguf_matvec.h')
const opencl_group_width = uint(32)

struct OpenClWeight {
	// Keep the matrix alive while the cached buffer is keyed by its address.
	weight &WeightMatrix
	buffer voidptr
}

struct OpenClVectorBuffer {
mut:
	buffer voidptr
	size   uint
}

struct OpenClProjector {
	api OpenClApi @[required]
mut:
	context          voidptr
	queue            voidptr
	kernel           voidptr
	q8_kernel        voidptr
	gpu_kv           map[string]voidptr
	attention_kernel voidptr
	attention_x      voidptr
	attention_y      voidptr
	codebooks        voidptr
	group_width      uint
	max_allocation   u64
	device           voidptr
	weights          map[u64]OpenClWeight
	input            OpenClVectorBuffer
	output           OpenClVectorBuffer
}

fn new_opencl_projector(require_gpu bool) !ProjectionDevice {
	api := load_opencl_api()!
	mut backend := OpenClProjector{ api: api }
	mut ready := false
	defer {
		if !ready {
			backend.close()
		}
	}
	platform, device, kind := api.select_device(require_gpu)!
	backend.device = device
	name := api.device_name(device)!
	mut little_endian := u32(0)
	check_opencl(api.get_device_info(device, cl_device_endian_little, sizeof(u32), &little_endian,
		unsafe { nil }), 'read device byte order')!
	if little_endian == 0 {
		return error('OpenCL projection requires a little-endian device')
	}
	mut max_allocation := u64(0)
	check_opencl(api.get_device_info(device, cl_device_max_alloc_size, sizeof(u64), &max_allocation,
		unsafe { nil }), 'read maximum buffer size')!
	backend.max_allocation = max_allocation
	mut status := i32(0)
	properties := [cl_context_platform, uint(platform), 0]!
	backend.context = api.create_context(&properties[0], 1, &device, unsafe { nil }, unsafe { nil },
		&status)
	check_opencl(status, 'create context')!
	// The default in-order queue sequences transfers and projection dispatches.
	backend.queue = api.create_queue(backend.context, device, 0, &status)
	check_opencl(status, 'create command queue')!
	program := api.projection_program(backend.context, device)!
	defer { api.release_program(program) }
	backend.kernel = api.projection_kernel(program, c'llama_v_matvec')!
	backend.q8_kernel = api.projection_kernel(program, c'llama_v_q8_matvec')!
	backend.attention_kernel = api.projection_kernel(program, c'llamav_attention')!
	backend.codebooks = backend.allocate(uint(iq_codebooks.len), cl_mem_read_only | cl_mem_copy_host_ptr,
		iq_codebook_data)!
	check_opencl(api.set_kernel_arg(backend.kernel, 4, sizeof(voidptr), &backend.codebooks),
		'bind IQ codebooks')!
	mut limit := uint(0)
	mut width := opencl_group_width
	for kernel in [backend.kernel, backend.q8_kernel] {
		check_opencl(api.get_kernel_group_info(kernel, device, cl_kernel_work_group_size,
			sizeof(uint), &limit, unsafe { nil }), 'read kernel work-group size')!
		for width > limit {
			width /= 2
		}
	}
	if width == 0 {
		return error('OpenCL projection kernel has no usable work-group size')
	}
	backend.group_width = width
	label := match kind {
		cl_device_gpu { 'GPU' }
		cl_device_accelerator { 'accelerator' }
		else { 'CPU' }
	}
	eprintln('llama-v: OpenCL on ${name} (${label})')
	ready = true
	return backend
}

fn (backend &OpenClProjector) device_memory() !DeviceMemory {
	mut total := u64(0)
	check_opencl(backend.api.get_device_info(backend.device, cl_device_global_mem_size, sizeof(u64),
		&total, unsafe { nil }), 'read global memory size')!
	return DeviceMemory{
		backend:      .opencl
		total:        total
		available:    total
		estimate:     'OpenCL global memory ceiling'
		ceiling_only: true
		max_buffer:   backend.max_allocation
		extra_bytes:  u64(iq_codebooks.len)
	}
}

fn (mut backend OpenClProjector) prepare(plan &OffloadPlan, matrices []&WeightMatrix) ! {
	if plan.attention.buffers.len > 0 {
		mut limit := uint(0)
		check_opencl(backend.api.get_kernel_group_info(backend.attention_kernel, backend.device, cl_kernel_work_group_size, sizeof(uint), &limit, unsafe { nil }), 'read attention group limit')!
		if limit < attention_lanes {
			return error('OpenCL attention requires 64 threads per group')
		}
		backend.attention_x = backend.allocate(uint(plan.attention.input_size) * sizeof(f32), cl_mem_read_only, unsafe { nil })!
		backend.attention_y = backend.allocate(uint(plan.attention.output_size) * sizeof(f32), cl_mem_write_only, unsafe { nil })!
		for name, words in plan.attention.buffers {
			backend.gpu_kv[name] = backend.allocate(uint(words) * sizeof(f32), cl_mem_read_write, unsafe { nil })!
		}
	}
	backend.reserve(mut backend.input, max_vector_bytes(plan.inputs), cl_mem_read_only)!
	backend.reserve(mut backend.output, max_vector_bytes(plan.outputs), cl_mem_write_only)!
	for matrix in matrices {
		if plan.uses_gpu(matrix) {
			backend.upload(matrix) or { return error('${matrix.name}: ${err}') }
		}
	}
}

fn (api &OpenClApi) projection_program(context voidptr, device voidptr) !voidptr {
	source := include_attention(opencl_shader.to_string().replace('#include "gguf_matvec.h"', opencl_gguf_matvec.to_string()))
	length := uint(source.len)
	pointer := &char(source.str)
	mut status := i32(0)
	program := api.create_program(context, 1, &pointer, &length, &status)
	check_opencl(status, 'create projection program')!
	status = api.build_program(program, 1, &device, c'-cl-std=CL1.2', unsafe { nil }, unsafe { nil })
	if status != 0 {
		log := api.build_log(program, device)
		api.release_program(program)
		return error('OpenCL compile projection program failed (status ${status})\n${log}')
	}
	return program
}

fn (api &OpenClApi) projection_kernel(program voidptr, name &char) !voidptr {
	mut status := i32(0)
	kernel := api.create_kernel(program, name, &status)
	check_opencl(status, 'load projection kernel')!
	return kernel
}

fn (backend &OpenClProjector) allocate(size uint, flags u64, data voidptr) !voidptr {
	if u64(size) > backend.max_allocation {
		return error('OpenCL buffer needs ${size} bytes, device limit is ${backend.max_allocation}')
	}
	mut status := i32(0)
	buffer := backend.api.create_buffer(backend.context, flags, size, data, &status)
	check_opencl(status, 'allocate ${size} buffer bytes')!
	return buffer
}

fn (mut backend OpenClProjector) overwrite_expert(slot &WeightMatrix, data []u8) ! {
	entry := backend.weights[u64(voidptr(slot))] or { return error('missing OpenCL expert slot') }
	check_opencl(backend.api.write_buffer(backend.queue, entry.buffer, cl_blocking, 0,
		uint(data.len), data.data, 0, unsafe { nil }, unsafe { nil }), 'upload expert')!
}

fn (mut backend OpenClProjector) upload(weight &WeightMatrix) !voidptr {
	key := u64(voidptr(weight))
	if entry := backend.weights[key] {
		return entry.buffer
	}
	data, size := if weight.kind.is_quantized() {
		voidptr(weight.packed.data), uint(weight.packed.len)
	} else {
		voidptr(weight.dense.data.data.data), uint(weight.dense.data.data.len) * sizeof(f32)
	}
	buffer := backend.allocate(size, cl_mem_read_only | cl_mem_copy_host_ptr, data)!
	backend.weights[key] = OpenClWeight{weight, buffer}
	return buffer
}

fn (backend &OpenClProjector) reserve(mut vector OpenClVectorBuffer, size uint, flags u64) !voidptr {
	if vector.size < size {
		replacement := backend.allocate(size, flags, unsafe { nil })!
		if !isnil(vector.buffer) {
			backend.api.release_buffer(vector.buffer)
		}
		vector.buffer = replacement
		vector.size = size
	}
	return vector.buffer
}

fn (mut backend OpenClProjector) project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	weight.check_input(input)!
	values := options.upload_vector(input)
	q8_1 := u32(values.len != input.len)
	check_opencl(backend.api.set_kernel_arg(backend.kernel, 5, sizeof(u32), &q8_1),
		'bind Q8_1 activation flag')!
	return backend.dispatch(backend.kernel, weight, values.data, uint(values.len) * sizeof(f32))
}

fn (mut backend OpenClProjector) project_q8_0(weight &WeightMatrix, input Q8Activations) ![]f32 {
	// Quants occupy a multiple of 32 bytes, so the following scales are F32-aligned.
	scale_bytes := uint(input.scales.len) * sizeof(f32)
	x_bytes := uint(input.quants.len) + scale_bytes
	if x_bytes > uint(max_int) {
		return error('OpenCL Q8_0 input exceeds the host vector limit')
	}
	mut data := []u8{len: int(x_bytes)}
	unsafe {
		vmemcpy(data.data, input.quants.data, input.quants.len)
		vmemcpy(&data[input.quants.len], input.scales.data, int(scale_bytes))
	}
	return backend.dispatch(backend.q8_kernel, weight, data.data, x_bytes)
}

fn (mut backend OpenClProjector) dispatch(kernel voidptr, weight &WeightMatrix, input voidptr, input_bytes uint) ![]f32 {
	matrix := backend.upload(weight)!
	output_bytes := uint(weight.rows) * sizeof(f32)
	x := backend.reserve(mut backend.input, input_bytes, cl_mem_read_only)!
	y := backend.reserve(mut backend.output, output_bytes, cl_mem_write_only)!
	check_opencl(backend.api.write_buffer(backend.queue, x, cl_blocking, 0, input_bytes, input,
		0, unsafe { nil }, unsafe { nil }), 'upload input vector')!
	// Non-quantized matrices are uploaded as F32 regardless of their GGUF storage type.
	kind := if weight.kind.is_quantized() { weight.kind } else { WeightKind.fp32 }
	projection := [u32(weight.cols), u32(kind.block_bytes()), u32(kind.block_elements()), u32(kind)]!
	for index, buffer in [&matrix, &x, &y] {
		check_opencl(backend.api.set_kernel_arg(kernel, u32(index), sizeof(voidptr), buffer),
			'bind projection buffer')!
	}
	check_opencl(backend.api.set_kernel_arg(kernel, 3, 4 * sizeof(u32), &projection[0]),
		'bind projection dimensions')!
	global := uint(weight.rows) * backend.group_width
	group := backend.group_width
	check_opencl(backend.api.enqueue_kernel(backend.queue, kernel, 1, unsafe { nil },
		&global, &group, 0, unsafe { nil }, unsafe { nil }), 'dispatch projection kernel')!
	mut output := []f32{len: weight.rows}
	check_opencl(backend.api.read_buffer(backend.queue, y, cl_blocking, 0, output_bytes,
		output.data, 0, unsafe { nil }, unsafe { nil }), 'download projection output')!
	return output
}

fn (mut backend OpenClProjector) run_attention(call &AttentionCall) ![]f32 {
	api := backend.api
	kv := backend.gpu_kv[call.name] or { return error('missing OpenCL KV buffer') }
	if call.restore.len > 0 {
		check_opencl(api.write_buffer(backend.queue, kv, cl_blocking, 0, uint(call.restore.len) * sizeof(f32), call.restore.data, 0, unsafe { nil }, unsafe { nil }), 'restore KV')!
	}
	x, y := backend.attention_x, backend.attention_y
	check_opencl(api.write_buffer(backend.queue, x, cl_blocking, 0, uint(call.input.len) * sizeof(f32), call.input.data, 0, unsafe { nil }, unsafe { nil }), 'upload QKV')!
	for i, buffer in [&kv, &x, &y] {
		check_opencl(api.set_kernel_arg(backend.attention_kernel, u32(i), sizeof(voidptr), buffer), 'bind attention buffer')!
	}
	group := uint(attention_lanes)
	global := uint(call.heads) * group
	check_opencl(api.enqueue_kernel(backend.queue, backend.attention_kernel, 1, unsafe { nil }, &global, &group, 0, unsafe { nil }, unsafe { nil }), 'dispatch attention')!
	mut output := []f32{len: call.output_size}
	check_opencl(api.read_buffer(backend.queue, y, cl_blocking, 0, uint(output.len) * sizeof(f32), output.data, 0, unsafe { nil }, unsafe { nil }), 'download attention')!
	return output
}

fn (mut backend OpenClProjector) close() {
	if !isnil(backend.queue) {
		backend.api.finish(backend.queue)
	}
	for _, cached in backend.weights {
		backend.api.release_buffer(cached.buffer)
	}
	for _, kv in backend.gpu_kv { backend.api.release_buffer(kv) }
	for buffer in [backend.input.buffer, backend.output.buffer, backend.codebooks, backend.attention_x,
		backend.attention_y] {
		if !isnil(buffer) {
			backend.api.release_buffer(buffer)
		}
	}
	for kernel in [backend.kernel, backend.q8_kernel, backend.attention_kernel] {
		if !isnil(kernel) {
			backend.api.release_kernel(kernel)
		}
	}
	if !isnil(backend.queue) {
		backend.api.release_queue(backend.queue)
	}
	if !isnil(backend.context) {
		backend.api.release_context(backend.context)
	}
	dl.close(backend.api.library)
}
