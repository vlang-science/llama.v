module engine

import encoding.binary
import math
import vsl.vulkan
import vtl

const packed_rows_per_group = 8
const packed_shape_words = 5
const packed_shape_bytes = packed_shape_words * int(sizeof(u32))
const packed_shader = $embed_file('../shaders/quantized_matvec.spv')
const affine_shader = $embed_file('../shaders/affine_matvec.spv')

// VTL handles dense Vulkan tensors. The packed GGUF shader uses VSL's raw
// storage buffers and compute dispatch so its weights stay quantized on device.
struct VulkanPackedProjection {
mut:
	weights         map[u64][]&vulkan.GpuBuffer
	pipeline        &vulkan.ComputePipeline = unsafe { nil }
	affine_pipeline &vulkan.ComputePipeline = unsafe { nil }
	shape           &vulkan.GpuBuffer       = unsafe { nil }
	shape_data      []u8
}

fn create_packed_pipeline(device &vulkan.Device, bytes []u8) !&vulkan.ComputePipeline {
	mut words := []u32{len: bytes.len / 4}
	for i in 0 .. words.len {
		words[i] = binary.little_endian_u32_at(bytes, i * 4)
	}
	return device.create_pipeline(words, 'main')
}

fn (mut packed VulkanPackedProjection) init(device &vulkan.Device) ! {
	// Reuse the shape binding so the kernel fits Vulkan 1.0's four-buffer minimum.
	mut shape_data := []u8{len: packed_shape_bytes + iq_codebooks.len}
	unsafe { vmemcpy(&shape_data[packed_shape_bytes], iq_codebook_data, iq_codebooks.len) }
	shape := device.buffer(vulkan.DeviceSize(shape_data.len))!
	pipeline := create_packed_pipeline(device, unsafe {
		packed_shader.data().vbytes(packed_shader.len)
	}) or {
		shape.release()
		return err
	}
	packed.shape = shape
	packed.shape_data = shape_data
	packed.pipeline = pipeline
}

fn (packed &VulkanPackedProjection) close() {
	if !isnil(packed.affine_pipeline) {
		packed.affine_pipeline.release()
	}
	if !isnil(packed.pipeline) {
		packed.pipeline.release()
		packed.shape.release()
	}
	for _, buffers in packed.weights {
		for buffer in buffers {
			buffer.release()
		}
	}
}

fn load_packed_shard(buffer &vulkan.GpuBuffer, data []u8) ! {
	if data.len % 4 == 0 {
		buffer.load(data)!
	} else {
		mut padded := []u8{len: (data.len + 3) & ~3}
		copy(mut padded, data)
		buffer.load(padded)!
	}
}

fn (mut backend VulkanProjector) overwrite_expert(slot &WeightMatrix, data []u8) ! {
	key := u64(voidptr(slot))
	if !slot.kind.is_quantized() {
		matrix := backend.weights[key] or { return error('missing Vulkan expert slot') }
		matrix.data.data.load(data)!
		return
	}
	buffers := backend.packed.weights[key] or { return error('missing packed Vulkan expert slot') }
	row_bytes := data.len / slot.rows
	shard_bytes := (packed_buffer_limit / row_bytes) * row_bytes
	for i, buffer in buffers {
		start := i * shard_bytes
		load_packed_shard(buffer, data[start..start + math.min(shard_bytes, data.len - start)])!
	}
}

fn upload_packed_matrix(device &vulkan.Device, packed []u8, bytes_per_buffer int) ![]&vulkan.GpuBuffer {
	mut buffers := []&vulkan.GpuBuffer{}
	mut complete := false
	defer {
		if !complete {
			for buffer in buffers {
				buffer.release()
			}
		}
	}
	for start := 0; start < packed.len; start += bytes_per_buffer {
		end := math.min(start + bytes_per_buffer, packed.len)
		data := packed[start..end]
		// The shader reads uint words. Pad only the final word in each buffer.
		aligned_size := (data.len + 3) & ~3
		buffer := device.buffer(vulkan.DeviceSize(aligned_size))!
		buffers << buffer
		load_packed_shard(buffer, data)!
	}
	complete = true
	return buffers
}

fn (mut backend VulkanProjector) packed_weights(weight &WeightMatrix) ![]&vulkan.GpuBuffer {
	key := u64(voidptr(weight))
	if buffers := backend.packed.weights[key] {
		return buffers
	}
	row_bytes := weight.packed.len / weight.rows
	if row_bytes < 1 || row_bytes > packed_buffer_limit {
		return error('invalid packed Vulkan row size ${row_bytes}')
	}
	rows := math.min(packed_buffer_limit / row_bytes, weight.rows)
	buffers := upload_packed_matrix(backend.anchor.data.data.device, weight.packed, rows * row_bytes)!
	backend.packed.weights[key] = buffers
	return buffers
}

fn (mut backend VulkanProjector) project_packed(weight &WeightMatrix, input &vtl.VulkanTensor[f32], q8_1 bool) ![]f32 {
	device := backend.anchor.data.data.device
	if isnil(backend.packed.pipeline) {
		backend.packed.init(device)!
	}
	block_bytes := weight.kind.block_bytes()
	blocks_per_row := weight.cols / weight.kind.block_elements()
	row_bytes := blocks_per_row * block_bytes
	weights := backend.packed_weights(weight)!
	rows_per_buffer := math.min(packed_buffer_limit / row_bytes, weight.rows)
	pipeline := if q8_1 {
		if isnil(backend.packed.affine_pipeline) {
			backend.packed.affine_pipeline = create_packed_pipeline(device, unsafe {
				affine_shader.data().vbytes(affine_shader.len)
			})!
		}
		backend.packed.affine_pipeline
	} else {
		backend.packed.pipeline
	}
	pipeline.update_buffer(1, input.data.data)!
	pipeline.update_buffer(3, backend.packed.shape)!
	mut result := []f32{len: weight.rows}
	for i, buffer in weights {
		start := i * rows_per_buffer
		rows := math.min(rows_per_buffer, weight.rows - start)
		output := backend.output_buffer(rows)!
		shape := [u32(rows), u32(blocks_per_row), u32(block_bytes), u32(weight.kind.block_elements()),
			u32(weight.kind)]!
		unsafe { vmemcpy(backend.packed.shape_data.data, &shape[0], packed_shape_bytes) }
		backend.packed.shape.load(backend.packed.shape_data)!
		pipeline.update_buffer(0, buffer)!
		pipeline.update_buffer(2, output.data.data)!
		groups := (rows + packed_rows_per_group - 1) / packed_rows_per_group
		work_items := if q8_1 { u32(rows) } else { u32(groups) * vulkan.workgroup_size_x }
		vulkan.dispatch_sync(device, pipeline, work_items, 1, 1)!
		mut bytes := unsafe { voidptr(&result[start]).vbytes(rows * int(sizeof(f32))) }
		output.data.data.store(mut bytes)!
	}
	return result
}
