module engine

import encoding.binary
import math
import runtime
import simd
import sync

// Keep each worker chunk large enough to amortize TaskGroup spawn and join overhead,
// and cap worker count to avoid oversubscribing memory-bandwidth-bound matvecs.
const min_elements_per_worker = i64(524_288)
const max_projection_workers = 8
const iq4_values = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]!

struct LinearQuantBlock {
	scale   f32
	bias    f32
	high    u32
	nibbles int
}

@[direct_array_access; inline]
fn linear_quant_block(data []u8, start int, kind WeightKind) LinearQuantBlock {
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	if kind == .q4_1 {
		return LinearQuantBlock{
			scale:   scale
			bias:    half_to_float(binary.little_endian_u16_at(data, start + 2))
			nibbles: start + 4
		}
	}
	signed := kind == .q5_0
	high_offset := start + if signed { 2 } else { 4 }
	return LinearQuantBlock{
		scale:   scale
		bias:    if signed {
			-16 * scale
		} else {
			half_to_float(binary.little_endian_u16_at(data, start + 2))
		}
		high:    binary.little_endian_u32_at(data, high_offset)
		nibbles: high_offset + 4
	}
}

@[direct_array_access; inline]
fn (block LinearQuantBlock) quant(data []u8, lane int) int {
	packed := data[block.nibbles + lane % 16]
	low := u32((packed >> (4 * (lane / 16))) & 15)
	return int(low | (((block.high >> lane) & 1) << 4))
}

@[inline]
fn (block LinearQuantBlock) weight(data []u8, lane int) f32 {
	return block.scale * f32(block.quant(data, lane)) + block.bias
}

// Q2_K and Q3_K apply per-group scales over 16 consecutive values.
struct SmallKGroup {
	scale     int
	minimum   int
	quants    int
	shift     int
	signs     int
	sign_mask u8
}

@[direct_array_access; inline]
fn small_k_group(data []u8, start int, kind WeightKind, group int) SmallKGroup {
	lane := group % 2 * 16
	plane := group / 2
	quants := start + group / 8 * 32 + lane
	shift := 2 * (plane % 4)
	if kind == .q2_k {
		scales := data[start + group]
		return SmallKGroup{
			scale:   int(scales & 15)
			minimum: int(scales >> 4)
			quants:  quants + 16
			shift:   shift
		}
	}
	// Four low bits and two high bits encode the signed scale with bias 32.
	low_scale := (data[start + 96 + group % 8] >> (4 * (group / 8))) & 15
	high_scale := (data[start + 104 + group % 4] >> (2 * (group / 4))) & 3
	return SmallKGroup{
		scale:     int(low_scale | (high_scale << 4)) - 32
		quants:    quants + 32
		shift:     shift
		signs:     start + lane
		sign_mask: u8(1 << plane)
	}
}

@[direct_array_access; inline]
fn (group SmallKGroup) quant(data []u8, lane int) int {
	mut value := int((data[group.quants + lane] >> group.shift) & 3)
	if group.sign_mask != 0 && (data[group.signs + lane] & group.sign_mask) == 0 {
		value -= 4
	}
	return value
}

@[direct_array_access; inline]
fn small_k_scales(data []u8, start int, kind WeightKind) (f32, f32) {
	if kind == .q2_k {
		return half_to_float(binary.little_endian_u16_at(data, start + 80)), half_to_float(binary.little_endian_u16_at(data, start +
			82))
	}
	return half_to_float(binary.little_endian_u16_at(data, start + 108)), 0
}

@[direct_array_access; inline]
fn iq4_group(data []u8, start int, kind WeightKind, group int) (int, int) {
	if kind == .iq4_nl {
		return start + 2, 1
	}
	low := (data[start + 4 + group / 2] >> (4 * (group % 2))) & 15
	high := (binary.little_endian_u16_at(data, start + 2) >> (2 * group)) & 3
	return start + 8 + group * 16, int(u16(low) | (high << 4)) - 32
}

@[direct_array_access; inline]
fn iq4_quant(data []u8, start int, lane int) int {
	code := (data[start + lane % 16] >> (4 * (lane / 16))) & 15
	return iq4_values[code]
}

@[direct_array_access]
fn decode_quant_block(data []u8, start int, kind WeightKind, mut output []f32, dest int) {
	if kind in [.iq1_s, .iq1_m] {
		decode_iq1_block(data, start, kind, mut output, dest)
		return
	}
	if kind.uses_iq_codebook() {
		decode_iq_block(data, start, kind, mut output, dest)
		return
	}
	if kind.is_ternary() {
		scale := ternary_scale(data, start, kind)
		for lane in 0 .. kind.block_elements() {
			output[dest + lane] = scale * f32(ternary_value(data, start, kind, lane))
		}
		return
	}
	if kind.uses_compact_block() {
		group_width := kind.compact_group_width()
		for group in 0 .. kind.block_elements() / group_width {
			scale := compact_scale(kind, data, start, group)
			first := group * group_width
			for lane in first .. first + group_width {
				output[dest + lane] = scale * f32(compact_value(kind, data, start, lane))
			}
		}
		return
	}
	if kind in [.iq4_nl, .iq4_xs] {
		d := half_to_float(binary.little_endian_u16_at(data, start))
		for group in 0 .. kind.block_elements() / 32 {
			quants, local_scale := iq4_group(data, start, kind, group)
			scale := d * f32(local_scale)
			for lane in 0 .. 32 {
				output[dest + group * 32 + lane] = scale * f32(iq4_quant(data, quants, lane))
			}
		}
		return
	}
	if kind.block_elements() == quant_block_size {
		block := linear_quant_block(data, start, kind)
		for lane in 0 .. quant_block_size {
			output[dest + lane] = block.weight(data, lane)
		}
		return
	}
	if kind in [.q2_k, .q3_k] {
		scale, minimum := small_k_scales(data, start, kind)
		for group in 0 .. 16 {
			packed := small_k_group(data, start, kind, group)
			d := scale * f32(packed.scale)
			m := minimum * f32(packed.minimum)
			for lane in 0 .. 16 {
				output[dest + group * 16 + lane] = d * f32(packed.quant(data, lane)) - m
			}
		}
		return
	}
	if kind == .q6_k {
		scale := half_to_float(binary.little_endian_u16_at(data, start + 208))
		for group in 0 .. 8 {
			half := group / 4
			low := start + half * 64 + (group % 2) * 32
			high := start + 128 + half * 32
			shift := 4 * (group % 4 / 2)
			high_shift := 2 * (group % 4)
			for lane in 0 .. 32 {
				local_scale := f32(i8(data[start + 192 + group * 2 + lane / 16])) * scale
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				output[dest + group * 32 + lane] = local_scale * f32(value - 32)
			}
		}
		return
	}
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	minimum := half_to_float(binary.little_endian_u16_at(data, start + 2))
	low := start + if kind == .q5_k { 48 } else { 16 }
	for group in 0 .. 8 {
		local_scale, local_min := if group < 4 {
			data[start + 4 + group] & 63, data[start + 8 + group] & 63
		} else {
			packed := data[start + 8 + group]
			sc := (packed & 15) | ((data[start + group] >> 6) << 4)
			mn := (packed >> 4) | ((data[start + 4 + group] >> 6) << 4)
			sc, mn
		}
		for lane in 0 .. 32 {
			packed := data[low + (group / 2) * 32 + lane]
			mut value := (packed >> (4 * (group % 2))) & 15
			if kind == .q5_k {
				value |= ((data[start + 16 + lane] >> group) & 1) << 4
			}
			output[dest + group * 32 + lane] = scale * f32(local_scale) * f32(value) - minimum * f32(local_min)
		}
	}
}

@[direct_array_access]
fn dot_quant_block(data []u8, start int, kind WeightKind, input []f32, col int) f32 {
	if kind in [.iq1_s, .iq1_m] {
		return dot_iq1_block(data, start, kind, input, col)
	}
	if kind.uses_iq_codebook() {
		return dot_iq_block(data, start, kind, input, col)
	}
	mut sum := f32(0)
	if kind.is_ternary() {
		scale := ternary_scale(data, start, kind)
		for lane in 0 .. kind.block_elements() {
			sum += (scale * f32(ternary_value(data, start, kind, lane))) * input[col + lane]
		}
		return sum
	}
	if kind.uses_compact_block() {
		group_width := kind.compact_group_width()
		for group in 0 .. kind.block_elements() / group_width {
			scale := compact_scale(kind, data, start, group)
			first := group * group_width
			for lane in first .. first + group_width {
				sum += scale * f32(compact_value(kind, data, start, lane)) * input[col + lane]
			}
		}
		return sum
	}
	if kind in [.iq4_nl, .iq4_xs] {
		d := half_to_float(binary.little_endian_u16_at(data, start))
		for group in 0 .. kind.block_elements() / 32 {
			quants, local_scale := iq4_group(data, start, kind, group)
			scale := d * f32(local_scale)
			for lane in 0 .. 32 {
				sum += (scale * f32(iq4_quant(data, quants, lane))) * input[col + group * 32 + lane]
			}
		}
		return sum
	}
	if kind.block_elements() == quant_block_size {
		block := linear_quant_block(data, start, kind)
		for lane in 0 .. quant_block_size {
			sum += block.weight(data, lane) * input[col + lane]
		}
		return sum
	}
	if kind in [.q2_k, .q3_k] {
		scale, minimum := small_k_scales(data, start, kind)
		for group in 0 .. 16 {
			packed := small_k_group(data, start, kind, group)
			d := scale * f32(packed.scale)
			m := minimum * f32(packed.minimum)
			for lane in 0 .. 16 {
				sum += (d * f32(packed.quant(data, lane)) - m) * input[col + group * 16 + lane]
			}
		}
		return sum
	}
	if kind == .q6_k {
		scale := half_to_float(binary.little_endian_u16_at(data, start + 208))
		for group in 0 .. 8 {
			half := group / 4
			low := start + half * 64 + (group % 2) * 32
			high := start + 128 + half * 32
			shift := 4 * (group % 4 / 2)
			high_shift := 2 * (group % 4)
			in_base := col + group * 32
			scale_lo := f32(i8(data[start + 192 + group * 2])) * scale
			scale_hi := f32(i8(data[start + 192 + group * 2 + 1])) * scale
			for lane in 0 .. 16 {
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				sum += (scale_lo * f32(value - 32)) * input[in_base + lane]
			}
			for lane in 16 .. 32 {
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				sum += (scale_hi * f32(value - 32)) * input[in_base + lane]
			}
		}
		return sum
	}
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	minimum := half_to_float(binary.little_endian_u16_at(data, start + 2))
	low := start + if kind == .q5_k { 48 } else { 16 }
	for group in 0 .. 8 {
		local_scale, local_min := if group < 4 {
			data[start + 4 + group] & 63, data[start + 8 + group] & 63
		} else {
			packed := data[start + 8 + group]
			sc := (packed & 15) | ((data[start + group] >> 6) << 4)
			mn := (packed >> 4) | ((data[start + 4 + group] >> 6) << 4)
			sc, mn
		}
		d_scale := scale * f32(local_scale)
		d_min := minimum * f32(local_min)
		low_base := low + (group / 2) * 32
		shift := 4 * (group % 2)
		in_base := col + group * 32
		if kind == .q5_k {
			for lane in 0 .. 32 {
				packed := data[low_base + lane]
				value := ((packed >> shift) & 15) | (((data[start + 16 + lane] >> group) & 1) << 4)
				sum += (d_scale * f32(value) - d_min) * input[in_base + lane]
			}
		} else {
			for lane in 0 .. 32 {
				packed := data[low_base + lane]
				value := (packed >> shift) & 15
				sum += (d_scale * f32(value) - d_min) * input[in_base + lane]
			}
		}
	}
	return sum
}

@[direct_array_access]
fn project_quant_blocks_range(data []u8, kind WeightKind, input []f32, out_ptr &f32, row_start int, row_end int) {
	width := kind.block_elements()
	stride := kind.block_bytes()
	row_bytes := (input.len / width) * stride
	mut offset := row_start * row_bytes
	for row in row_start .. row_end {
		mut sum := f32(0)
		for col := 0; col < input.len; col += width {
			sum += dot_quant_block(data, offset, kind, input, col)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

// The loader verifies that each row has complete blocks. The projector checks
// the input width before calling these kernels.
@[direct_array_access]
fn project_q8_0_range(data []u8, input []f32, out_ptr &f32, row_start int, row_end int) {
	row_bytes := (input.len / quant_block_size) * q8_block_bytes
	mut block := row_start * row_bytes
	for row in row_start .. row_end {
		mut sum := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(data, block))
			mut acc := simd.splat_f32x8(0)
			for j := 0; j < quant_block_size; j += 8 {
				base := block + 2 + j
				w := simd.f32x8(f32(i8(data[base])), f32(i8(data[base + 1])), f32(i8(data[base + 2])),
					f32(i8(data[base + 3])), f32(i8(data[base + 4])), f32(i8(data[base + 5])),
					f32(i8(data[base + 6])), f32(i8(data[base + 7])))
				x := simd.load_f32x8_at(input, col + j)
				acc = w.fma(x, acc)
			}
			sum += scale * acc.sum()
			block += q8_block_bytes
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

@[direct_array_access]
fn project_q4_0_range(data []u8, input []f32, out_ptr &f32, row_start int, row_end int) {
	row_bytes := (input.len / quant_block_size) * q4_block_bytes
	mut block := row_start * row_bytes
	for row in row_start .. row_end {
		mut sum := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(data, block))
			mut low_acc := simd.splat_f32x8(0)
			mut high_acc := simd.splat_f32x8(0)
			for j := 0; j < quant_block_size / 2; j += 8 {
				base := block + 2 + j
				v0 := data[base]
				v1 := data[base + 1]
				v2 := data[base + 2]
				v3 := data[base + 3]
				v4 := data[base + 4]
				v5 := data[base + 5]
				v6 := data[base + 6]
				v7 := data[base + 7]
				w_low := simd.f32x8(f32(int(v0 & 15) - 8), f32(int(v1 & 15) - 8), f32(int(v2 & 15) - 8),
					f32(int(v3 & 15) - 8), f32(int(v4 & 15) - 8), f32(int(v5 & 15) - 8),
					f32(int(v6 & 15) - 8), f32(int(v7 & 15) - 8))
				w_high := simd.f32x8(f32(int(v0 >> 4) - 8), f32(int(v1 >> 4) - 8), f32(int(v2 >> 4) - 8),
					f32(int(v3 >> 4) - 8), f32(int(v4 >> 4) - 8), f32(int(v5 >> 4) - 8),
					f32(int(v6 >> 4) - 8), f32(int(v7 >> 4) - 8))
				low_acc = w_low.fma(simd.load_f32x8_at(input, col + j), low_acc)
				high_acc = w_high.fma(simd.load_f32x8_at(input, col + quant_block_size / 2 + j),
					high_acc)
			}
			sum += scale * (low_acc.sum() + high_acc.sum())
			block += q4_block_bytes
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_quantized_range(data []u8, kind WeightKind, input []f32, out_ptr &f32, row_start int, row_end int) {
	match kind {
		.q4_0 { project_q4_0_range(data, input, out_ptr, row_start, row_end) }
		.q8_0 { project_q8_0_range(data, input, out_ptr, row_start, row_end) }
		else { project_quant_blocks_range(data, kind, input, out_ptr, row_start, row_end) }
	}
}

fn projection_workers(rows int, cols int) int {
	if rows < 4 || cols <= 0 {
		return 1
	}
	by_work := int((i64(rows) * i64(cols)) / min_elements_per_worker)
	if by_work < 2 {
		return 1
	}
	cpus := runtime.nr_cpus()
	return math.min(math.min(cpus, max_projection_workers), math.min(by_work, rows))
}

fn project_quantized(data []u8, kind WeightKind, input []f32, mut output []f32) ! {
	project_quantized_with_workers(data, kind, input, mut output, projection_workers(output.len,
		input.len))!
}

fn project_quantized_with_workers(data []u8, kind WeightKind, input []f32, mut output []f32, requested_workers int) ! {
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(output.len, requested_workers, fn [data, kind, input, out_ptr] (start int, end int) {
		project_quantized_range(data, kind, input, out_ptr, start, end)
	})!
}

fn project_row_stripes(rows int, requested_workers int, project fn (int, int)) ! {
	if rows == 0 {
		return
	}
	workers := math.min(requested_workers, rows)
	if workers <= 1 {
		project(0, rows)
		return
	}
	// Each worker owns a disjoint row stripe and writes only to out_ptr[row_start..row_end].
	sync.parallel_for(0, workers, fn [project, rows, workers] (worker int) {
		row_start := worker * rows / workers
		row_end := (worker + 1) * rows / workers
		project(row_start, row_end)
	}, workers: workers)
}

struct Q8Activations {
	quants      []i8
	scales      []f32
	sums        []int
	scaled_sums []f32
}

fn quantize_k_activations(input []f32) ?Q8Activations {
	width := 256
	if input.len % width != 0 {
		return none
	}
	mut quants := []i8{len: input.len}
	mut scales := []f32{len: input.len / width}
	mut sums := []int{len: input.len / 16}
	for start := 0; start < input.len; start += width {
		mut peak := f32(0)
		for i in start .. start + width {
			value := input[i]
			if math.is_nan(value) || math.is_inf(value, 0) {
				return none
			}
			if math.abs(value) > math.abs(peak) {
				peak = value
			}
		}
		if peak == 0 {
			continue
		}
		inverse := f32(-127) / peak
		if math.is_inf(inverse, 0) {
			return none
		}
		scales[start / width] = 1 / inverse
		for i in start .. start + width {
			quant := math.round_to_even(f32(inverse * input[i]))
			quants[i] = i8(math.min(127, quant))
			sums[i / 16] += int(quants[i])
		}
	}
	return Q8Activations{ quants: quants, scales: scales, sums: sums }
}

// Expand the activations used by the pinned integer dot products for the
// shared F32-input kernels.
fn projection_activations(kind WeightKind, input []f32) []f32 {
	if !kind.uses_compact_block() && !kind.is_ternary() && !kind.uses_iq_codebook()
		&& kind !in [.q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs] {
		return input
	}
	quantized := quantize_projection_input(kind, input) or { return input }
	return expand_q8_activations(quantized, if kind.uses_compact_block() {
		quant_block_size
	} else {
		kind.block_elements()
	})
}

fn expand_q8_activations(input Q8Activations, width int) []f32 {
	return []f32{len: input.quants.len, init: f32(input.quants[index]) * input.scales[index / width]}
}

fn quantize_projection_input(kind WeightKind, input []f32) ?Q8Activations {
	if kind == .iq4_nl || kind.uses_compact_block() {
		return quantize_q8_0_activations(input)
	}
	return quantize_k_activations(input)
}

fn quantize_q8_0_activations(input []f32) ?Q8Activations {
	return quantize_q8_32_activations(input, false)
}

fn quantize_q8_32_activations(input []f32, affine bool) ?Q8Activations {
	if input.len % quant_block_size != 0 {
		return none
	}
	mut quants := []i8{len: input.len}
	mut scales := []f32{len: input.len / quant_block_size}
	mut scaled_sums := []f32{len: if affine { scales.len } else { 0 }}
	for start := 0; start < input.len; start += quant_block_size {
		mut peak := f32(0)
		for i in start .. start + quant_block_size {
			if math.is_nan(input[i]) || math.is_inf(input[i], 0) {
				return none
			}
			peak = math.max(peak, math.abs(input[i]))
		}
		scale := peak / f32(127)
		if scale == 0 {
			continue
		}
		inverse := f32(1) / scale
		if math.is_inf(inverse, 0) {
			return none
		}
		block := start / quant_block_size
		scales[block] = half_to_float(float_to_half(scale))
		mut sum := 0
		for i in start .. start + quant_block_size {
			value := input[i] * inverse
			if affine {
				// The pinned portable Q8_1 reference rounds ties away from zero.
				quants[i] = i8(math.round(value))
				sum += int(quants[i])
			} else {
				quants[i] = i8(math.round_to_even(value))
			}
		}
		if affine {
			scaled_sums[block] = half_to_float(float_to_half(scale * f32(sum)))
		}
	}
	return Q8Activations{ quants: quants, scales: scales, scaled_sums: scaled_sums }
}

// GPUs use F32 storage for the integer codes, then read the scales and
// independently rounded sums from two contiguous arrays.
fn (options ProjectionOptions) upload_vector(input []f32) []f32 {
	if quantized := options.q8_1 {
		mut values := []f32{cap: input.len + 2 * quantized.scales.len}
		for quant in quantized.quants {
			values << f32(quant)
		}
		values << quantized.scales
		values << quantized.scaled_sums
		return values
	}
	return input
}

@[direct_array_access]
fn project_affine_q8_1_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	data := weight.packed
	stride := weight.kind.block_bytes()
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for index, input_scale in input.scales {
			block := linear_quant_block(data, offset, weight.kind)
			mut dot := 0
			for lane in 0 .. quant_block_size {
				dot += block.quant(data, lane) * int(input.quants[index * quant_block_size + lane])
			}
			sum += (block.scale * input_scale) * f32(dot) + block.bias * input.scaled_sums[index]
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_affine_q8_1(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_affine_q8_1_range(weight, input, out_ptr, start, end)
	})!
	return output
}

@[direct_array_access]
fn project_with_q8_0_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	data := weight.packed
	stride := weight.kind.block_bytes()
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for i, scale in input.scales {
			weight_scale := half_to_float(binary.little_endian_u16_at(data, offset))
			first := i * quant_block_size
			mut dot := 0
			if weight.kind == .q4_0 {
				for lane in 0 .. quant_block_size / 2 {
					packed := data[offset + 2 + lane]
					dot += (int(packed & 15) - 8) * int(input.quants[first + lane])
					dot += (int(packed >> 4) - 8) * int(input.quants[first + quant_block_size / 2 + lane])
				}
			} else if weight.kind == .q5_0 {
				block := linear_quant_block(data, offset, weight.kind)
				for lane in 0 .. quant_block_size {
					dot += (block.quant(data, lane) - 16) * int(input.quants[first + lane])
				}
			} else {
				for lane in 0 .. quant_block_size {
					dot += int(i8(data[offset + 2 + lane])) * int(input.quants[first + lane])
				}
			}
			sum += (scale * weight_scale) * f32(dot)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_with_q8_0(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_with_q8_0_range(weight, input, out_ptr, start, end)
	})!
	return output
}

@[direct_array_access]
fn project_small_k_range(data []u8, kind WeightKind, input Q8Activations, out_ptr &f32, start int, end int) {
	stride := kind.block_bytes()
	blocks := input.scales.len
	mut offset := start * blocks * stride
	for row in start .. end {
		mut sum := f32(0)
		for i, input_scale in input.scales {
			scale, minimum := small_k_scales(data, offset, kind)
			mut main := 0
			mut mins := 0
			for group in 0 .. 16 {
				packed := small_k_group(data, offset, kind, group)
				mut dot := 0
				group_start := (i * 16 + group) * 16
				for lane in 0 .. 16 {
					value := int(input.quants[group_start + lane])
					dot += packed.quant(data, lane) * value
				}
				main += packed.scale * dot
				mins += packed.minimum * input.sums[i * 16 + group]
			}
			sum -= (minimum * input_scale) * f32(mins)
			sum += (scale * input_scale) * f32(main)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_small_k(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_small_k_range(weight.packed, weight.kind, input, out_ptr, start, end)
	})!
	return output
}

@[direct_array_access]
fn project_iq4_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	stride := weight.kind.block_bytes()
	width := weight.kind.block_elements()
	data := weight.packed
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for i, input_scale in input.scales {
			scale := half_to_float(binary.little_endian_u16_at(data, offset))
			mut accum := 0
			for group in 0 .. width / 32 {
				quants, local_scale := iq4_group(data, offset, weight.kind, group)
				group_start := i * width + group * 32
				mut dot := 0
				for lane in 0 .. 32 {
					dot += iq4_quant(data, quants, lane) * int(input.quants[group_start + lane])
				}
				accum += local_scale * dot
			}
			sum += (scale * input_scale) * f32(accum)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_iq4(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_iq4_range(weight, input, out_ptr, start, end)
	})!
	return output
}
