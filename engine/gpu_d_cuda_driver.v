module engine

import dl

const cuda_shader = $embed_file('../shaders/cuda_matvec.ptx')
const cuda_threads = 128

struct CudaProjector {
	api           CudaApi @[required]
	context       voidptr
	module_handle voidptr
	kernel        voidptr
	codebooks     u64
mut:
	gpu_kv           map[string]u64
	attention_kernel voidptr
	attention_x      u64
	attention_y      u64
	weights          map[u64]u64
	inputs           map[int]u64
	outputs          map[int]u64
	previous         UploadedInput
}

fn new_cuda_projector() !ProjectionDevice {
	api := load_cuda_api()!
	mut context := voidptr(0)
	mut ready := false
	defer {
		if !ready {
			if !isnil(context) {
				api.context_destroy(context)
			}
			dl.close(api.library)
		}
	}
	api.check(api.init(0), 'initialize driver')!
	mut device := 0
	api.check(api.device_get(&device, 0), 'find device 0')!
	mut name := [128]char{}
	api.check(api.device_name(&name[0], name.len, device), 'read device name')!
	api.check(api.context_create(&context, 0, device), 'create context')!
	mut gpu_module := voidptr(0)
	// The driver JIT compiles the embedded PTX for the selected GPU.
	ptx := cuda_shader.to_string()
	api.check(api.module_load(&gpu_module, ptx.str), 'load projection PTX (requires Pascal or newer)')!
	mut kernel := voidptr(0)
	api.check(api.module_get_function(&kernel, gpu_module, c'llamav_matvec'), 'load projection kernel')!
	codebooks := api.allocate(uint(iq_codebooks.len))!
	api.check(api.copy_to_device(codebooks, iq_codebook_data, uint(iq_codebooks.len)),
		'upload IQ codebooks')!
	mut previous := voidptr(0)
	api.check(api.context_pop(&previous), 'detach context')!
	eprintln('llama-v: NVIDIA CUDA on ${unsafe { cstring_to_vstring(&name[0]) }}')
	ready = true
	return CudaProjector{ api: api, context: context, module_handle: gpu_module, kernel: kernel, codebooks: codebooks }
}

fn (api &CudaApi) allocate(bytes uint) !u64 {
	mut address := u64(0)
	api.check(api.mem_alloc(&address, bytes), 'allocate ${bytes} device bytes')!
	return address
}

fn (backend &CudaProjector) detach() {
	mut previous := voidptr(0)
	backend.api.check(backend.api.context_pop(&previous), 'detach context') or {
		eprintln('llama-v: ${err}')
	}
}

fn (backend &CudaProjector) device_memory() !DeviceMemory {
	backend.api.check(backend.api.context_push(backend.context), 'attach context')!
	defer { backend.detach() }
	mut available, mut total := u64(0), u64(0)
	backend.api.check(backend.api.mem_get_info(&available, &total), 'query free device memory')!
	return DeviceMemory{ backend: .cuda, total: total, available: available }
}

fn (mut backend CudaProjector) prepare(plan &OffloadPlan, matrices []&WeightMatrix) ! {
	backend.api.check(backend.api.context_push(backend.context), 'attach context')!
	defer { backend.detach() }
	if plan.attention.buffers.len > 0 {
		backend.api.check(backend.api.module_get_function(&backend.attention_kernel, backend.module_handle, c'llamav_attention'), 'load attention kernel')!
		backend.attention_x = backend.api.allocate(uint(plan.attention.input_size) * sizeof(u32))!
		backend.attention_y = backend.api.allocate(uint(plan.attention.output_size) * sizeof(f32))!
		for name, words in plan.attention.buffers {
			backend.gpu_kv[name] = backend.api.allocate(uint(words) * sizeof(u32))!
		}
	}
	for length, _ in plan.inputs {
		backend.api.vector_buffer(mut backend.inputs, length)!
	}
	for length, _ in plan.outputs {
		backend.api.vector_buffer(mut backend.outputs, length)!
	}
	for matrix in matrices {
		if plan.uses_gpu(matrix) {
			backend.upload(matrix) or { return error('${matrix.name}: ${err}') }
		}
	}
}

fn (api &CudaApi) vector_buffer(mut buffers map[int]u64, count int) !u64 {
	if address := buffers[count] {
		return address
	}
	address := api.allocate(uint(count) * sizeof(f32))!
	buffers[count] = address
	return address
}

fn (mut backend CudaProjector) overwrite_expert(slot &WeightMatrix, data []u8) ! {
	address := backend.weights[u64(voidptr(slot))] or { return error('missing CUDA expert slot') }
	backend.api.check(backend.api.context_push(backend.context), 'attach context')!
	defer { backend.detach() }
	backend.api.check(backend.api.copy_to_device(address, data.data, uint(data.len)), 'upload expert')!
}

fn (mut backend CudaProjector) upload(weight &WeightMatrix) !u64 {
	key := u64(voidptr(weight))
	if address := backend.weights[key] {
		return address
	}
	quantized := weight.kind.is_quantized()
	data, bytes := if quantized {
		weight.packed.data, uint(weight.packed.len)
	} else {
		weight.dense.data.data.data, uint(weight.dense.data.data.len) * sizeof(f32)
	}
	address := backend.api.allocate(bytes)!
	backend.api.check(backend.api.copy_to_device(address, data, bytes), 'upload weights') or {
		backend.api.mem_free(address)
		return err
	}
	backend.weights[key] = address
	return address
}

fn (mut backend CudaProjector) project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	weight.check_input(input)!
	backend.api.check(backend.api.context_push(backend.context), 'attach context')!
	defer { backend.detach() }
	matrix := backend.upload(weight)!
	values := options.upload_vector(input)
	x := backend.api.vector_buffer(mut backend.inputs, values.len)!
	y := backend.api.vector_buffer(mut backend.outputs, weight.rows)!
	bytes := unsafe { values.data.vbytes(values.len * int(sizeof(f32))) }
	if backend.previous.needs_upload(bytes) {
		backend.api.check(backend.api.copy_to_device(x, values.data, uint(bytes.len)),
			'upload input vector')!
		backend.previous.remember(bytes)
	}
	// Dense matrices are stored as F32. GGUF quantized matrices keep their original block layout.
	block_bytes := u32(if weight.kind.is_quantized() {
		weight.kind.block_bytes()
	} else {
		sizeof(f32)
	})
	block_items := u32(weight.kind.block_elements())
	kind := u32(if weight.kind.is_quantized() { weight.kind } else { .fp32 })
	rows, cols := u32(weight.rows), u32(weight.cols)
	rows_per_block := cuda_threads / 32
	blocks := (rows + rows_per_block - 1) / rows_per_block
	q8_1 := u32(values.len != input.len)
	mut args := [voidptr(&matrix), voidptr(&x), voidptr(&y), voidptr(&rows), voidptr(&cols),
		voidptr(&block_bytes), voidptr(&block_items), voidptr(&kind), voidptr(&backend.codebooks),
		voidptr(&q8_1)]!
	backend.api.check(backend.api.launch(backend.kernel, blocks, 1, 1, cuda_threads, 1, 1,
		0, unsafe { nil }, &args[0], unsafe { nil }), 'launch projection kernel')!
	mut output := []f32{len: weight.rows}
	backend.api.check(backend.api.copy_to_host(output.data, y, uint(output.len) * sizeof(f32)),
		'download projection output')!
	return output
}

fn (mut backend CudaProjector) run_attention(call &AttentionCall) ![]f32 {
	api := backend.api
	api.check(api.context_push(backend.context), 'attach context')!
	defer { backend.detach() }
	kv := backend.gpu_kv[call.name] or { return error('missing CUDA KV buffer') }
	if call.restore.len > 0 {
		api.check(api.copy_to_device(kv, call.restore.data, uint(call.restore.len) * sizeof(u32)), 'restore KV')!
	}
	x, y := backend.attention_x, backend.attention_y
	api.check(api.copy_to_device(x, call.input.data, uint(call.input.len) * sizeof(u32)), 'upload QKV')!
	mut args := [voidptr(&kv), voidptr(&x), voidptr(&y)]!
	api.check(api.launch(backend.attention_kernel, u32(call.heads), 1, 1, attention_lanes, 1, 1, 0, unsafe { nil }, &args[0], unsafe { nil }), 'launch attention')!
	output := []f32{len: call.output_size}
	api.check(api.copy_to_host(output.data, y, uint(output.len) * sizeof(f32)), 'download attention')!
	return output
}

fn (mut backend CudaProjector) close() {
	// The CUDA context owns the loaded module and all cached device allocations.
	backend.api.check(backend.api.context_destroy(backend.context), 'destroy context') or {
		eprintln('llama-v: ${err}')
	}
	dl.close(backend.api.library)
}
