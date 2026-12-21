module engine

import os
import vsl.vulkan
import vtl
import vtl.storage

const vulkan_attention = $embed_file('../shaders/attention.spv')

struct VulkanProjector {
	anchor &vtl.VulkanTensor[f32] = unsafe { nil }
mut:
	weights            map[u64]&vtl.VulkanTensor[f32]
	packed             VulkanPackedProjection
	inputs             map[int]&vtl.VulkanTensor[f32]
	outputs            map[int]&vtl.VulkanTensor[f32]
	previous           UploadedInput
	gpu_kv             map[string]&vulkan.GpuBuffer
	attention_pipeline &vulkan.ComputePipeline = unsafe { nil }
	attention_x        &vulkan.GpuBuffer       = unsafe { nil }
	attention_y        &vulkan.GpuBuffer       = unsafe { nil }
}

fn new_vulkan_projector() !ProjectionDevice {
	$if macos {
		// Keep MoltenVK warnings and errors and respect an explicit log level.
		os.setenv('MVK_CONFIG_LOG_LEVEL', '2', false)
	}
	anchor := vtl.zeros[f32]([1]).vulkan()!
	mut device := anchor.data.data.device
	// CI builds the tests with a software Vulkan driver. Release builds
	// keep the requirement to select a physical or virtual GPU.
	$if !vulkan_software_test ? {
		if device.device_type() == 'CPU' {
			name := device.gpu_name()
			anchor.release()
			device.release()!
			return error('Vulkan selected a CPU device (${name}); a GPU is required')
		}
	}
	eprintln('llama-v: VTL Vulkan on ${device.gpu_name()}')
	return VulkanProjector{ anchor: anchor }
}

fn (backend &VulkanProjector) device_memory() !DeviceMemory {
	device := backend.anchor.data.data.device
	types := vulkan_storage_types(device)!
	mut props := C.VkPhysicalDeviceMemoryProperties{}
	C.vkGetPhysicalDeviceMemoryProperties(device.physical_device, &props)
	required := vulkan.memory_property_host_visible_bit | vulkan.memory_property_host_coherent_bit
	for i in 0 .. int(props.memoryTypeCount) {
		kind := props.memoryTypes[i]
		if types & (u32(1) << i) != 0 && kind.propertyFlags & required == required {
			total := u64(props.memoryHeaps[kind.heapIndex].size)
			mut estimate := 'VK_EXT_memory_budget'
			mut ceiling_only := false
			available := vulkan_budget(device.physical_device, kind.heapIndex) or {
				estimate = 'Vulkan host-visible heap ceiling'
				ceiling_only = true
				total
			}
			return DeviceMemory{
				backend:      .vulkan
				total:        total
				available:    if available < total { available } else { total }
				estimate:     estimate
				ceiling_only: ceiling_only
				extra_bytes:  u64(packed_shape_bytes + iq_codebooks.len) + 3 * sizeof(u32)
			}
		}
	}
	return error('Vulkan device has no host-visible coherent heap')
}

fn (mut backend VulkanProjector) prepare(plan &OffloadPlan, matrices []&WeightMatrix) ! {
	if plan.attention.buffers.len > 0 {
		device := backend.anchor.data.data.device
		backend.attention_pipeline = create_packed_pipeline(device, unsafe { vulkan_attention.data().vbytes(vulkan_attention.len) })!
		backend.attention_x = device.buffer(vulkan.DeviceSize(plan.attention.input_size * sizeof(u32)))!
		backend.attention_y = device.buffer(vulkan.DeviceSize(plan.attention.output_size * sizeof(f32)))!
		for name, words in plan.attention.buffers {
			backend.gpu_kv[name] = device.buffer(vulkan.DeviceSize(words * sizeof(u32)))!
		}
	}
	for length, _ in plan.inputs {
		backend.input_buffer(length)!
	}
	for length, _ in plan.outputs {
		backend.output_buffer(length)!
	}
	if plan.has_packed {
		backend.packed.init(backend.anchor.data.data.device)!
	}
	for matrix in matrices {
		if !plan.uses_gpu(matrix) {
			continue
		}
		if matrix.kind.is_quantized() {
			backend.packed_weights(matrix) or { return error('${matrix.name}: ${err}') }
		} else {
			backend.dense_weights(matrix) or { return error('${matrix.name}: ${err}') }
		}
	}
}

fn (mut backend VulkanProjector) project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32 {
	weight.check_input(input)!
	values := options.upload_vector(input)
	x := backend.input_buffer(values.len)!
	bytes := unsafe { values.data.vbytes(values.len * int(sizeof(f32))) }
	if backend.previous.needs_upload(bytes) {
		x.data.data.load(bytes)!
		backend.previous.remember(bytes)
	}
	if weight.kind.is_quantized() {
		return backend.project_packed(weight, x, values.len != input.len)
	}

	matrix := backend.dense_weights(weight)!
	y := backend.output_buffer(weight.rows)!
	// Use the one-column GEMM path. VTL beta.3's GEMV returns zeros on MoltenVK.
	vtl.gemm_vulkan(y, matrix, x)!
	return y.data.to_array()
}

fn (mut backend VulkanProjector) dense_weights(weight &WeightMatrix) !&vtl.VulkanTensor[f32] {
	key := u64(voidptr(weight))
	if cached := backend.weights[key] {
		return cached
	}
	uploaded := weight.dense.vulkan(storage.vulkan_params_for_device(backend.anchor.data.data.device))!
	backend.weights[key] = uploaded
	return uploaded
}

fn (mut backend VulkanProjector) input_buffer(length int) !&vtl.VulkanTensor[f32] {
	if buffer := backend.inputs[length] {
		return buffer
	}
	buffer := vtl.vulkan_tensor_zeros_f32([length, 1], backend.anchor.data.data.device)!
	backend.inputs[length] = buffer
	return buffer
}

fn (mut backend VulkanProjector) output_buffer(rows int) !&vtl.VulkanTensor[f32] {
	if buffer := backend.outputs[rows] {
		return buffer
	}
	buffer := vtl.vulkan_tensor_zeros_f32([rows, 1], backend.anchor.data.data.device)!
	backend.outputs[rows] = buffer
	return buffer
}

fn (mut backend VulkanProjector) run_attention(call &AttentionCall) ![]f32 {
	kv := backend.gpu_kv[call.name] or { return error('missing Vulkan KV buffer') }
	if call.restore.len > 0 {
		kv.load(unsafe { call.restore.data.vbytes(call.restore.len * int(sizeof(u32))) })!
	}
	backend.attention_x.load(unsafe { call.input.data.vbytes(call.input.len * int(sizeof(u32))) })!
	pipeline := backend.attention_pipeline
	pipeline.update_buffer(0, kv)!
	pipeline.update_buffer(1, backend.attention_x)!
	pipeline.update_buffer(2, backend.attention_y)!
	// VSL converts its global size to dispatch counts in units of workgroup_size_x.
	vulkan.dispatch_sync(backend.anchor.data.data.device, pipeline, u32(call.heads) * vulkan.workgroup_size_x, 1, 1)!
	mut output := []f32{len: call.output_size}
	mut bytes := unsafe { output.data.vbytes(output.len * int(sizeof(f32))) }
	backend.attention_y.store(mut bytes)!
	return output
}

fn (mut backend VulkanProjector) close() {
	if !isnil(backend.attention_pipeline) { backend.attention_pipeline.release() }
	if !isnil(backend.attention_x) { backend.attention_x.release() }
	if !isnil(backend.attention_y) { backend.attention_y.release() }
	for _, kv in backend.gpu_kv { kv.release() }
	backend.packed.close()
	for _, value in backend.weights {
		value.release()
	}
	for _, value in backend.inputs {
		value.release()
	}
	for _, value in backend.outputs {
		value.release()
	}
	mut device := backend.anchor.data.data.device
	backend.anchor.release()
	device.release() or { eprintln('llama-v: Vulkan cleanup: ${err}') }
}
