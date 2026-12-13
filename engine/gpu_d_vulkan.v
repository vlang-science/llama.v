module engine

import os
import vsl.vulkan
import vtl
import vtl.storage

struct VulkanProjector {
	anchor &vtl.VulkanTensor[f32] = unsafe { nil }
mut:
	weights  map[u64]&vtl.VulkanTensor[f32]
	packed   VulkanPackedProjection
	inputs   map[int]&vtl.VulkanTensor[f32]
	outputs  map[int]&vtl.VulkanTensor[f32]
	previous UploadedInput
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
		if matrix.name !in plan.tensors {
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

fn (mut backend VulkanProjector) close() {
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
