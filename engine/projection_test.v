module engine

import os
import encoding.binary
import encoding.hex
import json2
import math
import vtl

$if linux && opencl ?&& gcboehm ?&& !no_gc_threads ? {
	@[c_extern]
	fn C.GC_get_thr_restart_signal() int
}

fn test_opencl_gc_restart_signal_does_not_conflict_with_llvm() {
	$if linux && opencl ?&& gcboehm ?&& !no_gc_threads ? {
		// Check the initialized collector even when no GC happens during the
		// parallel projection test. LLVM can replace the SIGXCPU handler.
		assert C.GC_get_thr_restart_signal() != int(os.Signal.xcpu)
	}
}

fn projection_test_backend() !ProjectionDevice {
	// CUDA tests require an explicit opt-in so the CUDA package can also be
	// tested on Windows runners without an NVIDIA GPU.
	if os.getenv('LLAMA_V_TEST_CUDA') == '1' {
		return new_projector(.cuda)
	}
	if os.getenv('LLAMA_V_TEST_METAL') == '1' {
		return new_projector(.metal)
	}
	if os.getenv('LLAMA_V_TEST_OPENCL') == '1' {
		return new_projector(.opencl)
	}
	$if vulkan ? {
		return new_projector(.vulkan)
	}
	return new_projector(.cpu)
}

fn test_projection_matches_known_product() ! {
	mut backend := projection_test_backend()!
	defer {
		backend.close()
	}
	dense := vtl.from_array([f32(1), 2, 3, 4, 5, 6], [2, 3])!
	weight := &WeightMatrix{ rows: 2, cols: 3, dense: dense }
	first := backend.project(weight, [f32(7), 8, 9])!
	assert first == [f32(50), 122]
	second := backend.project(weight, [f32(1), 0, -1])!
	assert second == [f32(-2), -2]
}

fn test_f16_and_bf16_matrices_project_as_f32() ! {
	mut backend := projection_test_backend()!
	defer { backend.close() }
	for kind in [WeightKind.fp16, .bf16] {
		words := if kind == .fp16 {
			[u16(0x3e00), 0xc000, 0x3800, 0x4400]
		} else {
			[u16(0x3fc0), 0xc000, 0x3f00, 0x4080]
		}
		mut data := []u8{cap: 8}
		for bits in words {
			data << binary.little_endian_get_u16(bits)
		}
		weight := matrix_from_weights(data, kind, 2, 2)
		assert weight.row(0) == [f32(1.5), -2]
		assert weight.row(1) == [f32(0.5), 4]
		actual := backend.project(weight, [f32(2), 3])!
		assert actual == [f32(-3), 13]
	}
}

fn test_packed_projection_preserves_binary16_subnormal_scales() ! {
	mut backend := projection_test_backend()!
	defer { backend.close() }
	mut bytes := []u8{len: q8_block_bytes}
	bytes[0] = 1
	bytes[2] = 1
	weight := matrix_from_weights(bytes, .q8_0, 1, quant_block_size)
	mut input := []f32{len: quant_block_size}
	input[0] = 1
	actual := backend.project(weight, input)!
	assert actual == [f32(1.0 / 16777216.0)]
}

fn test_q8_integer_projection_matches_cpu_block_accumulation() ! {
	rows := 2
	blocks := 65
	cols := blocks * quant_block_size
	mut bytes := []u8{cap: rows * blocks * q8_block_bytes}
	for block in 0 .. rows * blocks {
		bytes << binary.little_endian_get_u16(float_to_half(f32(block % 7 + 1) / 64))
		for lane in 0 .. quant_block_size {
			bytes << u8(i8((block * 19 + lane * 11) % 187 - 93))
		}
	}
	weight := matrix_from_weights(bytes, .q8_0, rows, cols)
	input := []f32{len: cols, init: f32((index * 49) % 137 - 68) / 89}
	quantized := quantize_q8_0_activations(input) or { panic('invalid Q8_0 test activations') }
	expected := project_with_q8_0(weight, quantized)!
	mut handle := ProjectorHandle{
		q8_activation_mode: .opencl_integer
		projector:          projection_test_backend()!
	}
	defer { handle.close() }
	actual := handle.project_weight(weight, input)!
	for row in 0 .. rows {
		assert math.abs(actual[row] - expected[row]) <= 0.0001
	}
}

fn test_packed_projections_match_f32() ! {
	mut reference := CpuProjector{}
	mut backend := projection_test_backend()!
	defer {
		backend.close()
	}
	rows := 9
	cols := 3 * quant_block_size
	input := []f32{len: cols, init: f32(index % 13 - 6) / 4}
	other_input := []f32{len: cols, init: f32(index % 7 - 3) / 8}
	scales := [u16(0x3800), 0xbc00, 0x4000, 0x3400]
	for kind in [WeightKind.q4_0, .q8_0] {
		stride := kind.block_bytes()
		block_count := rows * cols / quant_block_size
		mut packed := []u8{len: block_count * stride}
		for block in 0 .. block_count {
			scale := scales[block % scales.len]
			start := block * stride
			packed[start] = u8(scale)
			packed[start + 1] = u8(scale >> 8)
			for j in 0 .. stride - 2 {
				packed[start + 2 + j] = if kind == .q4_0 {
					u8(((j + block) & 15) | (((2 * j + block + 1) & 15) << 4))
				} else {
					u8((j * 17 + block * 39) & 255)
				}
			}
		}
		weight := &WeightMatrix{ rows: rows, cols: cols, kind: kind, packed: packed }
		mut decoded := vtl.zeros[f32]([rows, cols])
		decode_weights(packed, kind, mut decoded.data.data)
		dense := &WeightMatrix{ rows: rows, cols: cols, dense: decoded }
		assert weight.row(rows - 1) == dense.row(rows - 1)
		for vector in [input, other_input] {
			expected := reference.project(dense, vector)!
			actual := backend.project(weight, vector)!
			assert actual == expected
		}
	}
}

fn test_mixed_ggml_formats_match_known_values() ! {
	mut backend := projection_test_backend()!
	defer { backend.close() }
	for kind in [WeightKind.q4_1, .q5_0, .q5_1, .q4_k, .q5_k, .q6_k] {
		cols := kind.block_elements()
		mut packed := []u8{len: kind.block_bytes()}
		mut expected := []f32{}
		if kind == .q4_1 {
			packed[1], packed[3] = u8(0x38), u8(0x34)
			for i in 4 .. packed.len { packed[i] = 0x21 }
			expected = []f32{len: cols, init: if index < 16 { f32(0.75) } else { f32(1.25) }}
		} else if kind in [.q5_0, .q5_1] {
			packed[1] = 0x38
			high := if kind == .q5_0 { 2 } else { 4 }
			if kind == .q5_1 {
				packed[3] = 0x34
			}
			for i in high .. high + 4 { packed[i] = 0x55 }
			for i in high + 4 .. packed.len { packed[i] = 0x21 }
			for lane in 0 .. cols {
				low := if lane < 16 { 1 } else { 2 }
				value := low + if lane % 2 == 0 { 16 } else { 0 }
				expected << if kind == .q5_0 {
					f32(value - 16) * 0.5
				} else {
					f32(value) * 0.5 + 0.25
				}
			}
		} else if kind == .q6_k {
			packed[209] = 0x3c
			for i in 0 .. 128 { packed[i] = 0x21 }
			for i in 128 .. 192 { packed[i] = 0xaa }
			for i in 192 .. 208 { packed[i] = 1 }
			expected = []f32{len: cols, init: f32(1 + index % 128 / 64)}
		} else {
			packed[1], packed[3] = u8(0x3c), u8(0x3c)
			for i in 4 .. 12 { packed[i] = 1 }
			for i in 12 .. 16 { packed[i] = 0x11 }
			if kind == .q5_k {
				for i in 16 .. 48 { packed[i] = 0xaa }
			}
			for i in packed.len - 128 .. packed.len { packed[i] = 0x32 }
			high := if kind == .q5_k { f32(18) } else { f32(2) }
			expected = []f32{len: cols, init: if index / 32 % 2 == 0 { f32(1) } else { high }}
		}
		weight := matrix_from_weights(packed, kind, 1, cols)
		assert weight.row(0) == expected
		input := []f32{len: cols, init: f32(index % 11 - 5)}
		mut sum := f32(0)
		for i, value in expected { sum += value * input[i] }
		actual := backend.project(weight, input)!
		assert actual == [sum]
	}
}

fn test_parallel_quantized_projections_match_serial_bit_for_bit() ! {
	rows := 256
	cols := 256
	input := []f32{len: cols, init: f32((index % 17) - 8) * 0.125}
	mut backend := projection_test_backend()!
	defer { backend.close() }
	for kind in [WeightKind.q4_0, .q8_0, .q4_1, .q5_0, .q5_1, .q4_k, .q5_k, .q6_k] {
		blocks := (rows * cols) / kind.block_elements()
		stride := kind.block_bytes()
		mut packed := []u8{len: blocks * stride}
		for b in 0 .. blocks {
			base := b * stride
			packed[base + 1] = 0x38
			if kind in [.q4_1, .q4_k, .q5_k] {
				packed[base + 3] = 0x34
			} else if kind == .q6_k {
				packed[base + 209] = 0x38
			}
			for j in 4 .. stride - 2 {
				packed[base + j] = u8((b * 13 + j * 7) & 255)
			}
		}
		mut serial := []f32{len: rows}
		project_quantized_range(packed, kind, input, unsafe { &f32(serial.data) }, 0, rows)
		mut parallel := []f32{len: rows}
		project_quantized_with_workers(packed, kind, input, mut parallel, 4)!
		assert parallel == serial
		weight := &WeightMatrix{ rows: rows, cols: cols, kind: kind, packed: packed }
		actual := backend.project(weight, input)!
		assert actual == serial
	}
}

fn test_k_quantized_projections_round_q8_k_activations() {
	mut input := []f32{len: 3 * 256}
	input[0], input[1], input[2], input[3] = -127, 0.5, 1.5, -2.5
	input[256], input[257], input[258], input[259] = 254, 1, 3, -5
	for kind in [WeightKind.q2_k, .q3_k, .q4_k, .q5_k, .q6_k] {
		values := projection_activations(kind, input)
		assert values[..4] == [f32(-127), 0, 2, -2]
		assert values[256..260] == [f32(254), 0, 4, -4]
		assert values[512..].all(it == 0)
	}
	assert projection_activations(.q4_0, input) == input
}

struct QuantFixture {
	reference   string
	rows        int
	cols        int
	input       []f32
	gelu_input  []f32
	gelu_output []f32
	fp8_bits    []u32
	cases       []QuantFixtureCase
}

struct QuantFixtureCase {
	kind               string
	packed             string
	last_row           []f32
	projection         []f32
	rounded_projection []f32
}

fn test_low_bit_k_quants_against_pinned_ggml() {
	check_quant_fixture('k-quants', {
		'q2_K': WeightKind.q2_k
		'q3_K': WeightKind.q3_k
	})!
}

fn test_affine_quants_against_pinned_ggml() ! {
	check_quant_fixture('affine-quants', {
		'q4_1': WeightKind.q4_1
		'q5_1': WeightKind.q5_1
	})!
}

fn test_affine_projection_covers_multiple_workgroups() ! {
	rows := 257
	kind := WeightKind.q4_1
	width := kind.block_elements()
	stride := kind.block_bytes()
	mut packed := []u8{len: rows * stride}
	for row in 0 .. rows {
		// Zero scale and a minimum of 1 or 2 make each row's result exact.
		packed[row * stride + 3] = if row % 2 == 0 { u8(0x3c) } else { u8(0x40) }
	}
	weight := matrix_from_weights(packed, kind, rows, width)
	mut handle := ProjectorHandle{ projector: projection_test_backend()! }
	defer { handle.close() }
	input := []f32{len: width, init: 1}
	actual := handle.project_weight(weight, input)!
	assert actual == []f32{len: rows, init: f32(width * (1 + index % 2))}
}

fn test_iq4_quants_against_pinned_ggml() {
	check_quant_fixture('iq4', {
		'iq4_nl': WeightKind.iq4_nl
		'iq4_xs': WeightKind.iq4_xs
	})!
}

fn test_iq1_quants_against_pinned_ggml() ! {
	check_quant_fixture('iq1', {
		'iq1_s': WeightKind.iq1_s
		'iq1_m': WeightKind.iq1_m
	})!
}

fn test_iq2_quants_against_pinned_ggml() ! {
	check_quant_fixture('iq2', {
		'iq2_xxs': WeightKind.iq2_xxs
		'iq2_xs':  WeightKind.iq2_xs
		'iq2_s':   WeightKind.iq2_s
	})!
}

fn test_iq3_quants_against_pinned_ggml() ! {
	check_quant_fixture('iq3', {
		'iq3_xxs': WeightKind.iq3_xxs
		'iq3_s':   WeightKind.iq3_s
	})!
}

fn test_compact_quants_against_pinned_ggml() {
	check_quant_fixture('compact-quants', {
		'mxfp4':   WeightKind.mxfp4
		'nvfp4':   .nvfp4
		'q1_0':    .q1_0
		'q2_0':    .q2_0
		'f8_e4m3': .f8_e4m3
	})!
	assert math.f32_bits(mxfp4_scale(0)) == 0x00200000
	assert math.f32_bits(mxfp4_scale(1)) == 0x00400000
	assert nvfp4_scale(1) == f32(1.0 / 1024.0)
	assert nvfp4_scale(126) == 224
	assert nvfp4_scale(127) == 0
}

fn test_ternary_quants_against_pinned_ggml() ! {
	check_quant_fixture('ternary-quants', {
		'tq1_0': WeightKind.tq1_0
		'tq2_0': WeightKind.tq2_0
	})!
}

fn test_matmul_scales_select_expert_and_output_channel() ! {
	weights := [u8(0x38), 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38]
	scales := [f32(0.5), 1, 2, 4]
	g := Gguf{
		tensors: {
			'experts.weight': TensorInfo{
				shape: [2, 2, 2]
				kind:  .f8_e4m3
				size:  8
				count: 8
				data:  unsafe { &u8(weights.data) }
			}
			'experts.scale':  TensorInfo{
				shape: [2, 2]
				kind:  .fp32
				size:  16
				count: 4
				data:  unsafe { &u8(scales.data) }
			}
		}
	}
	if _ := g.expert_matrices('experts.weight', 2, 2, 2) {
		assert false, 'FP8 matmul weights require loaded companion scales'
	}
	layout := g.with_weight_scales()!
	assert layout.tensors.len == 1
	matrices := layout.expert_matrices('experts.weight', 2, 2, 2)!
	mut handle := ProjectorHandle{ projector: CpuProjector{} }
	first := handle.project_weight(matrices[0], [f32(1), 1])!
	second := handle.project_weight(matrices[1], [f32(1), 1])!
	assert first == [f32(1), 2] && second == [f32(4), 8]
	mut broken := Gguf{ tensors: g.tensors.clone() }
	scale := broken.tensors['experts.scale']!
	broken.tensors.delete('experts.scale')
	if _ := broken.with_weight_scales() {
		assert false, 'FP8 GGUF weights require a companion scale'
	}
	broken.tensors['experts.scale'] = TensorInfo{ ...scale, shape: [4] }
	if _ := broken.with_weight_scales() {
		assert false, 'expert scales must match the expert or output channel dimensions'
	}
}

fn check_quant_fixture(name string, kinds map[string]WeightKind) ! {
	path := os.join_path(@VMODROOT, 'tests', 'reference', name + '.json')
	fixture := json2.decode[QuantFixture](os.read_file(path)!)!
	assert fixture.reference == '1579b02545274244eb159d204218d8dfab37baf0'
	assert fixture.cases.map(it.kind).sorted() == kinds.keys().sorted()
	assert fixture.input.len == fixture.cols
	assert fixture.gelu_input.len == fixture.gelu_output.len
	assert fixture.gelu_input.map(gelu_with_half_rounding(it)) == fixture.gelu_output
	if name == 'compact-quants' {
		assert fixture.fp8_bits.len == 256
		for code, bits in fixture.fp8_bits {
			value := fp8_e4m3_to_float(u8(code))
			if math.is_nan(math.f32_from_bits(bits)) {
				assert math.is_nan(value)
			} else {
				assert math.f32_bits(value) == bits
			}
		}
	}
	mut handle := ProjectorHandle{ projector: projection_test_backend()! }
	defer { handle.close() }
	mut cpu := ProjectorHandle{ projector: CpuProjector{} }
	for example in fixture.cases {
		kind := kinds[example.kind]!
		packed := hex.decode(example.packed)!
		assert packed.len == fixture.rows * fixture.cols / kind.block_elements() * kind.block_bytes()
		weight := matrix_from_weights(packed, kind, fixture.rows, fixture.cols)
		row := weight.row(fixture.rows - 1)
		assert row.len == example.last_row.len
		for i, expected in example.last_row {
			assert math.abs(row[i] - expected) <= 0.000002, '${kind} lane ${i}'
		}
		input := projection_activations(kind, fixture.input)
		actual := handle.projector.project(weight, fixture.input)!
		rounded := if name == 'affine-quants' {
			handle.project_weight(weight, fixture.input)!
		} else {
			handle.projector.project(weight, input)!
		}
		assert actual.len == fixture.rows
		assert rounded.len == fixture.rows
		for i in 0 .. fixture.rows {
			assert math.abs(actual[i] - example.projection[i]) <= 0.0001, '${kind} projection row ${i}'
			assert math.abs(rounded[i] - example.rounded_projection[i]) <= 0.0001, '${kind} rounded projection row ${i}'
		}
		cpu_projection := cpu.project_weight(weight, fixture.input)!
		for i in 0 .. fixture.rows {
			assert math.abs(cpu_projection[i] - example.rounded_projection[i]) <= 0.0001, '${kind} CPU projection row ${i}'
		}
		if kind.is_ternary() {
			experts := 3
			rows := fixture.rows / experts
			assert rows * experts == fixture.rows
			g := Gguf{
				tensors: {
					'experts.weight': TensorInfo{
						shape: [fixture.cols, rows, experts]
						kind:  kind
						size:  u64(packed.len)
						count: u64(fixture.rows) * u64(fixture.cols)
						data:  unsafe { &u8(packed.data) }
					}
				}
			}
			matrices := g.expert_matrices('experts.weight', rows, fixture.cols, experts)!
			for expert, matrix in matrices {
				values := handle.projector.project(matrix, input)!
				for row, value in values {
					expected := example.rounded_projection[expert * rows + row]
					assert math.abs(value - expected) <= 0.0001, '${kind} expert ${expert} row ${row}'
				}
			}
		}
	}
}

fn test_binary16_rounding_boundaries() {
	assert float_to_half(1.00048828125) == 0x3c00
	assert float_to_half(1.00146484375) == 0x3c02
	assert float_to_half(half_to_float(0x0001) / 2) == 0
	assert float_to_half(half_to_float(0x0001) * 1.5) == 2
	assert float_to_half(65519) == 0x7bff
	assert float_to_half(65520) == 0x7c00
	for bits in 0 .. 65536 {
		value := u16(bits)
		decoded := half_to_float(value)
		if !math.is_nan(decoded) {
			assert float_to_half(decoded) == value
		}
	}
}
