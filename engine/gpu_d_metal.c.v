module engine

$if macos {
	#flag darwin -framework Metal
	#flag darwin -framework Foundation
	#flag darwin -I @VMODROOT/engine
	#include "metal_abi.h"
	#include <objc/runtime.h>
	#include <objc/message.h>
}

fn C.MTLCreateSystemDefaultDevice() voidptr
fn C.objc_getClass(&char) voidptr
fn C.sel_registerName(&char) voidptr
fn C.objc_msgSend()

const metal_shader = $embed_file('../shaders/metal_matvec.metal')
const metal_gguf_matvec = $embed_file('../shaders/gguf_matvec.h')

// Objective-C message sends must use the method's actual ABI signature.
type MetalGetObject = fn (voidptr, voidptr) voidptr
type MetalGetSize = fn (voidptr, voidptr) uint
type MetalSend = fn (voidptr, voidptr)
type MetalSendObject = fn (voidptr, voidptr, voidptr)
type MetalObjectWithArgument = fn (voidptr, voidptr, voidptr) voidptr
type MetalObjectWithError = fn (voidptr, voidptr, voidptr, &voidptr) voidptr
type MetalNewLibrary = fn (voidptr, voidptr, voidptr, voidptr, &voidptr) voidptr
type MetalNewBuffer = fn (voidptr, voidptr, uint, uint) voidptr
type MetalSetResource = fn (voidptr, voidptr, voidptr, uint, uint)
type MetalDispatch = fn (voidptr, voidptr, MetalSize, MetalSize)

// ABI layout of MTLSize, three NSUInteger values passed by value.
struct MetalSize {
	width  uint
	height uint = 1
	depth  uint = 1
}

struct MetalProjection {
	rows        u32
	cols        u32
	block_bytes u32
	block_items u32
	kind        WeightKind
	q8_1        u32
}

struct MetalWeight {
	// Keep the matrix alive while its address identifies a cached buffer.
	weight &WeightMatrix
	buffer voidptr
}

struct MetalProjector {
	device          voidptr
	queue           voidptr
	pipeline        voidptr
	library         voidptr
	simd_width      uint
	max_buffer_size uint
mut:
	gpu_kv             map[string]voidptr
	attention_pipeline voidptr
	attention_x        voidptr
	attention_y        voidptr
	weights            map[u64]MetalWeight
	input              MetalVectorBuffer
	output             MetalVectorBuffer
	codebooks          voidptr
}

struct MetalVectorBuffer {
mut:
	buffer   voidptr
	capacity uint
}

fn metal_object(object voidptr, selector &char) voidptr {
	send := unsafe { MetalGetObject(voidptr(C.objc_msgSend)) }
	return send(object, C.sel_registerName(selector))
}

fn metal_size(object voidptr, selector &char) uint {
	send := unsafe { MetalGetSize(voidptr(C.objc_msgSend)) }
	return send(object, C.sel_registerName(selector))
}

fn metal_send(object voidptr, selector &char) {
	send := unsafe { MetalSend(voidptr(C.objc_msgSend)) }
	send(object, C.sel_registerName(selector))
}

fn metal_pool() voidptr {
	allocated := metal_object(C.objc_getClass(c'NSAutoreleasePool'), c'alloc')
	return metal_object(allocated, c'init')
}

fn metal_string(value string) voidptr {
	send := unsafe { MetalObjectWithArgument(voidptr(C.objc_msgSend)) }
	return send(C.objc_getClass(c'NSString'), C.sel_registerName(c'stringWithUTF8String:'),
		value.str)
}

fn metal_c_string(string_object voidptr) string {
	bytes := metal_object(string_object, c'UTF8String')
	if isnil(bytes) {
		return ''
	}
	return unsafe { cstring_to_vstring(&char(bytes)) }.clone()
}

fn metal_error(operation string, reason voidptr) IError {
	if isnil(reason) {
		return error('Metal ${operation} failed')
	}
	description := metal_c_string(metal_object(reason, c'localizedDescription'))
	return error('Metal ${operation}: ${description}')
}

fn new_metal_projector() !ProjectionDevice {
	pool := metal_pool()
	defer { metal_send(pool, c'drain') }
	device := C.MTLCreateSystemDefaultDevice()
	if isnil(device) {
		return error('Metal device unavailable')
	}
	mut ready := false
	defer {
		if !ready {
			metal_send(device, c'release')
		}
	}
	source := include_attention(metal_shader.to_string().replace('#include "gguf_matvec.h"', metal_gguf_matvec.to_string()))
	new_library := unsafe { MetalNewLibrary(voidptr(C.objc_msgSend)) }
	mut reason := voidptr(0)
	library := new_library(device, C.sel_registerName(c'newLibraryWithSource:options:error:'),
		metal_string(source), voidptr(0), &reason)
	if isnil(library) {
		return metal_error('compile projection shader', reason)
	}
	defer { if !ready { metal_send(library, c'release') } }
	new_function := unsafe { MetalObjectWithArgument(voidptr(C.objc_msgSend)) }
	function := new_function(library, C.sel_registerName(c'newFunctionWithName:'),
		metal_string('llama_v_matvec'))
	if isnil(function) {
		return error('Metal projection kernel missing from shader library')
	}
	defer { metal_send(function, c'release') }
	queue := metal_object(device, c'newCommandQueue')
	if isnil(queue) {
		return error('Metal could not create a command queue')
	}
	defer {
		if !ready {
			metal_send(queue, c'release')
		}
	}
	new_pipeline := unsafe { MetalObjectWithError(voidptr(C.objc_msgSend)) }
	reason = voidptr(0)
	pipeline := new_pipeline(device, C.sel_registerName(c'newComputePipelineStateWithFunction:error:'),
		function, &reason)
	if isnil(pipeline) {
		return metal_error('create projection pipeline', reason)
	}
	width := metal_size(pipeline, c'threadExecutionWidth')
	mut backend := MetalProjector{
		device:          device
		queue:           queue
		pipeline:        pipeline
		library:         library
		simd_width:      width
		max_buffer_size: metal_size(device, c'maxBufferLength')
	}
	backend.codebooks = backend.allocate(uint(iq_codebooks.len)) or {
		metal_send(pipeline, c'release')
		return err
	}
	unsafe { C.memcpy(metal_object(backend.codebooks, c'contents'), iq_codebook_data, iq_codebooks.len) }
	eprintln('llama-v: Metal on ${metal_c_string(metal_object(device, c'name'))}')
	ready = true
	return backend
}

fn (backend &MetalProjector) device_memory() !DeviceMemory {
	total := u64(metal_size(backend.device, c'recommendedMaxWorkingSetSize'))
	used := u64(metal_size(backend.device, c'currentAllocatedSize'))
	return DeviceMemory{
		backend:    .metal
		total:      total
		available:  if used < total { total - used } else { 0 }
		estimate:   'recommended working set less current allocations'
		max_buffer: u64(backend.max_buffer_size)
	}
}

fn (mut backend MetalProjector) prepare(plan &OffloadPlan, matrices []&WeightMatrix) ! {
	pool := metal_pool()
	defer { metal_send(pool, c'drain') }
	if plan.attention.buffers.len > 0 {
		new_function := unsafe { MetalObjectWithArgument(voidptr(C.objc_msgSend)) }
		function := new_function(backend.library, C.sel_registerName(c'newFunctionWithName:'), metal_string('llamav_attention'))
		if isnil(function) { return error('Metal attention kernel missing') }
		defer { metal_send(function, c'release') }
		new_pipeline := unsafe { MetalObjectWithError(voidptr(C.objc_msgSend)) }
		mut reason := voidptr(0)
		backend.attention_pipeline = new_pipeline(backend.device, C.sel_registerName(c'newComputePipelineStateWithFunction:error:'), function, &reason)
		if isnil(backend.attention_pipeline) {
			return metal_error('create attention pipeline', reason)
		}
		backend.attention_x = backend.allocate(uint(plan.attention.input_size) * sizeof(f32))!
		backend.attention_y = backend.allocate(uint(plan.attention.output_size) * sizeof(f32))!
		for name, words in plan.attention.buffers {
			backend.gpu_kv[name] = backend.allocate(uint(words) * sizeof(f32))!
		}
	}
	backend.input.reserve(backend, max_vector_bytes(plan.inputs))!
	backend.output.reserve(backend, max_vector_bytes(plan.outputs))!
	for matrix in matrices {
		if plan.uses_gpu(matrix) {
			backend.upload(matrix) or { return error('${matrix.name}: ${err}') }
		}
	}
}

fn (backend &MetalProjector) allocate(bytes uint) !voidptr {
	if bytes > backend.max_buffer_size {
		return error('Metal buffer needs ${bytes} bytes, device limit is ${backend.max_buffer_size}')
	}
	send := unsafe { MetalNewBuffer(voidptr(C.objc_msgSend)) }
	// MTLResourceStorageModeShared gives both the CPU and GPU access to the buffer.
	buffer := send(backend.device, C.sel_registerName(c'newBufferWithLength:options:'), bytes, 0)
	if isnil(buffer) {
		return error('Metal could not allocate ${bytes} buffer bytes')
	}
	return buffer
}

fn (mut backend MetalProjector) overwrite_expert(slot &WeightMatrix, data []u8) ! {
	entry := backend.weights[u64(voidptr(slot))] or { return error('missing Metal expert slot') }
	unsafe { C.memcpy(metal_object(entry.buffer, c'contents'), data.data, data.len) }
}

fn (mut backend MetalProjector) upload(weight &WeightMatrix) !voidptr {
	key := u64(voidptr(weight))
	if cached := backend.weights[key] {
		return cached.buffer
	}
	data, bytes := if weight.kind.is_quantized() {
		weight.packed.data, uint(weight.packed.len)
	} else {
		weight.dense.data.data.data, uint(weight.dense.data.data.len) * sizeof(f32)
	}
	buffer := backend.allocate(bytes)!
	unsafe { C.memcpy(metal_object(buffer, c'contents'), data, bytes) }
	backend.weights[key] = MetalWeight{weight, buffer}
	return buffer
}

fn (mut vector MetalVectorBuffer) reserve(backend &MetalProjector, bytes uint) !voidptr {
	if vector.capacity < bytes {
		buffer := backend.allocate(bytes)!
		metal_send(vector.buffer, c'release')
		vector.buffer = buffer
		vector.capacity = bytes
	}
	return vector.buffer
}

fn (mut backend MetalProjector) project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	weight.check_input(input)!
	pool := metal_pool()
	defer { metal_send(pool, c'drain') }
	matrix := backend.upload(weight)!
	values := options.upload_vector(input)
	input_bytes := uint(values.len) * sizeof(f32)
	output_bytes := uint(weight.rows) * sizeof(f32)
	x := backend.input.reserve(backend, input_bytes)!
	y := backend.output.reserve(backend, output_bytes)!
	unsafe { C.memcpy(metal_object(x, c'contents'), values.data, input_bytes) }

	shape := MetalProjection{
		rows:        u32(weight.rows)
		cols:        u32(weight.cols)
		block_bytes: u32(weight.kind.block_bytes())
		block_items: u32(weight.kind.block_elements())
		kind:        if weight.kind.is_quantized() { weight.kind } else { .fp32 }
		q8_1:        u32(values.len != input.len)
	}
	backend.dispatch_metal(backend.pipeline, matrix, x, y, uint(weight.rows), backend.simd_width, &shape)!
	output := []f32{len: weight.rows}
	unsafe { C.memcpy(output.data, metal_object(y, c'contents'), output_bytes) }
	return output
}

fn (backend &MetalProjector) dispatch_metal(pipeline voidptr, matrix voidptr, x voidptr, y voidptr, groups uint, width uint, shape &MetalProjection) ! {
	command := metal_object(backend.queue, c'commandBuffer')
	if isnil(command) {
		return error('Metal could not create a command buffer')
	}
	encoder := metal_object(command, c'computeCommandEncoder')
	if isnil(encoder) {
		return error('Metal could not create a compute encoder')
	}
	set_pipeline := unsafe { MetalSendObject(voidptr(C.objc_msgSend)) }
	set_pipeline(encoder, C.sel_registerName(c'setComputePipelineState:'), pipeline)
	set_resource := unsafe { MetalSetResource(voidptr(C.objc_msgSend)) }
	set_buffer := C.sel_registerName(c'setBuffer:offset:atIndex:')
	set_resource(encoder, set_buffer, matrix, 0, 0)
	set_resource(encoder, set_buffer, x, 0, 1)
	set_resource(encoder, set_buffer, y, 0, 2)
	if !isnil(shape) {
		set_resource(encoder, C.sel_registerName(c'setBytes:length:atIndex:'), shape, sizeof(MetalProjection), 3)
		set_resource(encoder, set_buffer, backend.codebooks, 0, 4)
	}
	dispatch := unsafe { MetalDispatch(voidptr(C.objc_msgSend)) }
	dispatch(encoder, C.sel_registerName(c'dispatchThreadgroups:threadsPerThreadgroup:'),
		MetalSize{ width: groups }, MetalSize{ width: width })
	metal_send(encoder, c'endEncoding')
	metal_send(command, c'commit')
	metal_send(command, c'waitUntilCompleted')
	// MTLCommandBufferStatusCompleted = 4.
	if metal_size(command, c'status') != 4 {
		return metal_error('run projection', metal_object(command, c'error'))
	}
}

fn (mut backend MetalProjector) run_attention(call &AttentionCall) ![]f32 {
	pool := metal_pool()
	defer { metal_send(pool, c'drain') }
	kv := backend.gpu_kv[call.name] or { return error('missing Metal KV buffer') }
	if call.restore.len > 0 {
		unsafe { C.memcpy(metal_object(kv, c'contents'), call.restore.data, uint(call.restore.len) * sizeof(f32)) }
	}
	unsafe { C.memcpy(metal_object(backend.attention_x, c'contents'), call.input.data, uint(call.input.len) * sizeof(f32)) }
	backend.dispatch_metal(backend.attention_pipeline, kv, backend.attention_x, backend.attention_y, uint(call.heads), attention_lanes, unsafe { nil })!
	output := []f32{len: call.output_size}
	unsafe { C.memcpy(output.data, metal_object(backend.attention_y, c'contents'), uint(output.len) * sizeof(f32)) }
	return output
}

fn (mut backend MetalProjector) close() {
	for _, kv in backend.gpu_kv { metal_send(kv, c'release') }
	metal_send(backend.attention_x, c'release')
	metal_send(backend.attention_y, c'release')
	metal_send(backend.attention_pipeline, c'release')
	metal_send(backend.library, c'release')
	for _, weight in backend.weights {
		metal_send(weight.buffer, c'release')
	}
	backend.weights.clear()
	metal_send(backend.input.buffer, c'release')
	metal_send(backend.output.buffer, c'release')
	metal_send(backend.codebooks, c'release')
	metal_send(backend.pipeline, c'release')
	metal_send(backend.queue, c'release')
	metal_send(backend.device, c'release')
}
