module engine

import math

// Shared by host and device caches. The numeric values also identify the device layout in shaders/attention.h.
pub enum GpuKvType {
	fp32 = 0
	fp16 = 1
	q8_0 = 2
}

pub fn parse_gpu_kv_type(name string) !GpuKvType {
	return parse_kv_type(name, '--gpu-kv-type')
}

pub fn parse_host_kv_type(name string) !GpuKvType {
	return parse_kv_type(name, '--host-kv-type')
}

fn parse_kv_type(name string, flag string) !GpuKvType {
	return match name {
		'f32' { GpuKvType.fp32 }
		'f16' { GpuKvType.fp16 }
		'q8_0' { GpuKvType.q8_0 }
		else { return error('${flag} expects f32, f16 or q8_0') }
	}
}

pub fn (kind GpuKvType) label() string {
	return match kind {
		.fp32 { 'F32' }
		.fp16 { 'F16' }
		.q8_0 { 'Q8_0' }
	}
}

// Count 32-bit words for one head's K and V together. The final Q8_0
// group can be short. It never shares a scale with the following head.
fn (kind GpuKvType) head_words(width int) int {
	return match kind {
		.fp32 { 2 * width }
		.fp16 { width }
		.q8_0 { (width + 31) / 32 + 2 * ((width + 3) / 4) }
	}
}

fn (kind GpuKvType) pack_row(mut dst []u32, keys []f32, values []f32, width int) ! {
	words := kind.head_words(width)
	for head in 0 .. keys.len / width {
		row := head * words
		base := head * width
		match kind {
			.fp32 {
				for j in 0 .. width {
					dst[row + j] = math.f32_bits(keys[base + j])
					dst[row + width + j] = math.f32_bits(values[base + j])
				}
			}
			.fp16 {
				for j in 0 .. width {
					dst[row + j] = kv_half_pair(keys[base + j], values[base + j])!
				}
			}
			.q8_0 {
				pack_q8_head(mut dst[row..row + words], keys[base..base + width],
					values[base..base + width])!
			}
		}
	}
}

@[inline]
fn kv_half_pair(k f32, v f32) !u32 {
	lo, hi := float_to_half(k), float_to_half(v)
	if (lo & 0x7c00) == 0x7c00 || (hi & 0x7c00) == 0x7c00 {
		return error('KV value or scale exceeds finite binary16 range, use F32 KV storage')
	}
	return u32(lo) | (u32(hi) << 16)
}

// Layout per head: paired binary16 scales, signed K bytes, signed V bytes.
// K and V have independent symmetric scales for each group of 32 values.
fn pack_q8_head(mut dst []u32, keys []f32, values []f32) ! {
	scales := (keys.len + 31) / 32
	words := (keys.len + 3) / 4
	for block in 0 .. scales {
		start := block * 32
		end := math.min(start + 32, keys.len)
		k_scale := pack_q8_group(mut dst[scales + 8 * block..], keys[start..end])!
		v_scale := pack_q8_group(mut dst[scales + words + 8 * block..], values[start..end])!
		dst[block] = kv_half_pair(k_scale, v_scale)!
	}
}

fn pack_q8_group(mut dst []u32, values []f32) !f32 {
	mut peak := f32(0)
	for value in values {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return error('non-finite KV input')
		}
		peak = math.max(peak, math.abs(value))
	}
	scale := peak / f32(127)
	// A binary16 scale that rounds to zero represents an all-zero block.
	inverse := if float_to_half(scale) == 0 { f32(0) } else { f32(1) / scale }
	for word in 0 .. (values.len + 3) / 4 {
		mut bits := u32(0)
		for j in 0 .. math.min(4, values.len - 4 * word) {
			q := i8(math.round_to_even(values[4 * word + j] * inverse))
			bits |= u32(u8(q)) << (8 * j)
		}
		dst[word] = bits
	}
	return scale
}
