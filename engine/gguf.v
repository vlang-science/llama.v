module engine

import encoding.binary
import math

const model_byte_limit = u64(12) * 1024 * 1024 * 1024
const f32_weight_byte_limit = 768 * 1024 * 1024
const gguf_header_limit = 64 * 1024 * 1024
const tokenizer_metadata_limit = u64(1048576)

type Metadata = []bool
	| []f32
	| []i32
	| []string
	| []u32
	| SkippedMetadata
	| bool
	| f32
	| i32
	| string
	| u16
	| u32

struct SkippedMetadata {}

struct Reader {
	data []u8
mut:
	pos int
}

struct TensorInfo {
	shape  []int
	kind   WeightKind
	offset u64
	size   u64
	count  u64
	data   &u8 = unsafe { nil }
mut:
	scales []f32
}

struct Gguf {
	meta map[string]Metadata
mut:
	tensors map[string]TensorInfo
	offload &OffloadLayout = unsafe { nil }
}

fn (mut r Reader) take(n u64) ![]u8 {
	if n > u64(r.data.len - r.pos) {
		return error('truncated GGUF at byte ${r.pos}')
	}
	start := r.pos
	r.pos += int(n)
	return r.data[start..r.pos]
}

fn (mut r Reader) uint32() !u32 {
	return binary.little_endian_u32(r.take(4)!)
}

fn (mut r Reader) uint64() !u64 {
	return binary.little_endian_u64(r.take(8)!)
}

fn (mut r Reader) string() !string {
	size := r.uint64()!
	return r.take(size)!.bytestr()
}

fn metadata_width(kind u32) !u64 {
	return match kind {
		0, 1, 7 { u64(1) }
		2, 3 { u64(2) }
		4, 5, 6 { u64(4) }
		10, 11, 12 { u64(8) }
		else { error('unsupported GGUF metadata type ${kind}') }
	}
}

fn (mut r Reader) metadata(key string) !Metadata {
	kind := r.uint32()!
	match kind {
		2 { return binary.little_endian_u16(r.take(2)!) }
		4 { return r.uint32()! }
		5 { return i32(r.uint32()!) }
		6 { return math.f32_from_bits(r.uint32()!) }
		7 { return r.take(1)![0] != 0 }
		8 { return r.string()! }
		9 {
			item_kind := r.uint32()!
			count := r.uint64()!
			width := if item_kind == 8 { u64(8) } else { metadata_width(item_kind)! }
			if count > u64(r.data.len - r.pos) / width {
				return error('truncated GGUF array ${key}')
			}
			match key {
				'tokenizer.ggml.tokens', 'tokenizer.ggml.merges' {
					if item_kind != 8 || count > tokenizer_metadata_limit {
						return error('invalid GGUF array: ${key}')
					}
					mut tokens := []string{cap: int(count)}
					for _ in 0 .. int(count) {
						tokens << r.string()!
					}
					return tokens
				}
				'tokenizer.ggml.scores', 'xielu.alpha_n', 'xielu.alpha_p', 'xielu.beta',
				'xielu.eps' {
					limit := if key == 'tokenizer.ggml.scores' {
						tokenizer_metadata_limit
					} else {
						128
					}
					if item_kind != 6 || count > limit {
						return error('invalid GGUF float array: ${key}')
					}
					mut scores := []f32{len: int(count)}
					for i in 0 .. scores.len {
						scores[i] = math.f32_from_bits(r.uint32()!)
					}
					return scores
				}
				'tokenizer.ggml.token_type' {
					if item_kind != 5 || count > tokenizer_metadata_limit {
						return error('invalid tokenizer token types')
					}
					mut types := []i32{len: int(count)}
					for i in 0 .. types.len {
						types[i] = i32(r.uint32()!)
					}
					return types
				}
				'clip.vision.image_mean', 'clip.vision.image_std' {
					if item_kind != 6 || count != 3 {
						return error('invalid RGB normalization metadata: ${key}')
					}
					mut values := []f32{len: 3}
					for i in 0 .. values.len {
						values[i] = math.f32_from_bits(r.uint32()!)
					}
					return values
				}
				'adapter.alora.invocation_tokens' {
					if item_kind != 4 {
						return error('invalid GGUF LoRA invocation tokens')
					}
					mut tokens := []u32{len: int(count)}
					for i in 0 .. tokens.len {
						tokens[i] = r.uint32()!
					}
					return tokens
				}
				'qwen3vl.rope.dimension_sections' {
					if item_kind !in [u32(4), 5] || count != 4 {
						return error('invalid Qwen3VL RoPE dimension sections')
					}
					mut sections := []u32{len: 4}
					for i in 0 .. sections.len {
						sections[i] = r.uint32()!
					}
					return sections
				}
				'lfm2.attention.head_count_kv' {
					if item_kind !in [u32(4), 5] || count > 128 {
						return error('invalid LFM2 KV head counts')
					}
					mut heads := []i32{len: int(count)}
					for i in 0 .. heads.len {
						heads[i] = i32(r.uint32()!)
					}
					return heads
				}
				'gemma-embedding2.attention.head_count', 'gemma-embedding2.attention.head_count_kv',
				'gemma4.attention.head_count', 'gemma4.attention.head_count_kv',
				'gemma4.feed_forward_length', 'gemma4.expert_feed_forward_length' {
					if item_kind !in [u32(4), 5] || count > 128 {
						return error('invalid layer dimensions in ${key}')
					}
					mut heads := []u32{len: int(count)}
					for i in 0 .. heads.len {
						heads[i] = r.uint32()!
					}
					return heads
				}
				'clip.vision.is_deepstack_layers' {
					if item_kind != 7 || count > 128 {
						return error('invalid vision DeepStack layer flags')
					}
					return r.take(count)!.map(it != 0)
				}
				'gemma2.attention.sliding_window_pattern', 'gemma3.attention.sliding_window_pattern',
				'gemma-embedding.attention.sliding_window_pattern',
				'gemma-embedding2.attention.sliding_window_pattern',
				'gemma4.attention.sliding_window_pattern' {
					if item_kind !in [u32(4), 5, 7] || count > 128 {
						return error('invalid form of ${key}')
					}
					mut pattern := []bool{len: int(count)}
					if item_kind == 7 {
						for i, value in r.take(count)! {
							pattern[i] = value != 0
						}
					} else {
						for i in 0 .. pattern.len {
							pattern[i] = r.uint32()! != 0
						}
					}
					return pattern
				}
				else {
					if item_kind == 8 {
						for _ in 0 .. int(count) {
							size := r.uint64()!
							r.take(size)!
						}
					} else {
						r.take(count * width)!
					}
				}
			}
		}
		else {
			r.take(metadata_width(kind)!)!
		}
	}
	return SkippedMetadata{}
}

fn (g &Gguf) value[T](key string) !T {
	value := g.meta[key] or { return error('missing GGUF metadata: ${key}') }
	if value is T {
		return value
	}
	return error('invalid GGUF metadata type: ${key}')
}

fn (g &Gguf) optional[T](key string, fallback T) !T {
	if key in g.meta {
		return g.value[T](key)
	}
	return fallback
}

fn read_gguf_region(data &u8, size u64) !Gguf {
	// Only expose the metadata prefix as a V array. Weight offsets are 64 bit.
	header_size := if size < gguf_header_limit { int(size) } else { gguf_header_limit }
	mut r := Reader{ data: unsafe { voidptr(data).vbytes(header_size) } }
	if r.take(4)!.bytestr() != 'GGUF' || r.uint32()! !in [u32(2), 3] {
		return error('expected a little-endian GGUF v2 or v3 file')
	}
	tensor_count := r.uint64()!
	meta_count := r.uint64()!
	if tensor_count > 4096 || meta_count > 4096 {
		return error('invalid GGUF tensor or metadata count')
	}
	mut meta := map[string]Metadata{}
	for _ in 0 .. int(meta_count) {
		key := r.string()!
		if key in meta {
			return error('duplicate GGUF metadata: ${key}')
		}
		meta[key] = r.metadata(key)!
	}
	g := Gguf{ meta: meta }
	alignment := g.optional[u32]('general.alignment', 32)!
	if alignment < 8 || alignment > 1048576 || alignment & (alignment - 1) != 0 {
		return error('invalid GGUF alignment')
	}
	mut tensors := map[string]TensorInfo{}
	for _ in 0 .. int(tensor_count) {
		name := r.string()!
		if name in tensors {
			return error('duplicate GGUF tensor: ${name}')
		}
		dimensions := r.uint32()!
		if dimensions < 1 || dimensions > 4 {
			return error('unsupported shape for tensor ${name}')
		}
		mut shape := []int{cap: int(dimensions)}
		mut count := u64(1)
		for _ in 0 .. int(dimensions) {
			dimension := r.uint64()!
			if dimension == 0 || dimension > u64(max_int) || dimension > max_u64 / count {
				return error('invalid dimensions for tensor ${name}')
			}
			count *= dimension
			shape << int(dimension)
		}
		type_id := r.uint32()!
		kind := match type_id {
			0 { WeightKind.fp32 }
			1 { WeightKind.fp16 }
			2 { WeightKind.q4_0 }
			3 { WeightKind.q4_1 }
			6 { WeightKind.q5_0 }
			7 { WeightKind.q5_1 }
			8 { WeightKind.q8_0 }
			9 { WeightKind.q8_1 }
			10 { WeightKind.q2_k }
			11 { WeightKind.q3_k }
			12 { WeightKind.q4_k }
			13 { WeightKind.q5_k }
			14 { WeightKind.q6_k }
			15 { WeightKind.q8_k }
			16 { WeightKind.iq2_xxs }
			17 { WeightKind.iq2_xs }
			18 { WeightKind.iq3_xxs }
			19 { WeightKind.iq1_s }
			20 { WeightKind.iq4_nl }
			21 { WeightKind.iq3_s }
			22 { WeightKind.iq2_s }
			23 { WeightKind.iq4_xs }
			24 { WeightKind.int8 }
			25 { WeightKind.int16 }
			26 { WeightKind.int32 }
			27 { WeightKind.int64 }
			28 { WeightKind.fp64 }
			29 { WeightKind.iq1_m }
			30 { WeightKind.bf16 }
			34 { WeightKind.tq1_0 }
			35 { WeightKind.tq2_0 }
			39 { WeightKind.mxfp4 }
			40 { WeightKind.nvfp4 }
			41 { WeightKind.q1_0 }
			42 { WeightKind.q2_0 }
			43 { WeightKind.f8_e4m3 }
			else { return error('unsupported GGML type ${type_id} for tensor ${name}') }
		}
		offset := r.uint64()!
		if offset % alignment != 0 {
			return error('invalid offset alignment for tensor ${name}')
		}
		if shape[0] % kind.block_elements() != 0 {
			return error('invalid quantized row width for tensor ${name}')
		}
		blocks := count / u64(kind.block_elements())
		block_bytes := u64(kind.block_bytes())
		if blocks > max_u64 / block_bytes {
			return error('tensor ${name} exceeds the supported byte range')
		}
		tensors[name] = TensorInfo{ shape: shape, kind: kind, offset: offset, size: blocks * block_bytes, count: count }
	}
	if tensor_count == 0 {
		return Gguf{ meta: meta, tensors: tensors }
	}
	align := int(alignment)
	start := (r.pos + align - 1) / align * align
	if start > r.data.len {
		return error('truncated GGUF tensor padding')
	}
	mut ranges := []TensorInfo{cap: int(tensor_count)}
	for name, info in tensors {
		with_data := TensorInfo{ ...info, data: unsafe { data + u64(start) } }
		tensors[name] = with_data
		ranges << with_data
	}
	ranges.sort(a.offset < b.offset)
	mut end := u64(0)
	bytes_left := size - u64(start)
	for info in ranges {
		if info.offset < end || info.offset > bytes_left || info.size > bytes_left - info.offset {
			return error('invalid GGUF tensor data range at offset ${info.offset}')
		}
		end = info.offset + info.size
	}
	return Gguf{ meta: meta, tensors: tensors }
}

fn (g &Gguf) check_weight_budget(options ModelOptions) !ModelOptions {
	mut decoded_bytes := u64(0)
	mut gpu_bytes := u64(0)
	for _, info in g.tensors {
		if info.kind.is_auxiliary() {
			continue
		}
		mut device_bytes := info.size
		if info.shape.len == 1 || !info.kind.is_quantized() {
			if info.count > (options.max_decoded_weight_bytes - decoded_bytes) / sizeof(f32) {
				return error('decoded F32 weights exceed the ${options.max_decoded_weight_bytes}-byte limit')
			}
			device_bytes = info.count * sizeof(f32)
			decoded_bytes += device_bytes
		}
		if options.backend != .cpu && info.shape.len > 1 {
			if device_bytes > options.max_gpu_weight_bytes - gpu_bytes {
				return error('GPU weight data exceeds the ${options.max_gpu_weight_bytes}-byte limit')
			}
			gpu_bytes += device_bytes
		}
	}
	return ModelOptions{
		...options
		max_decoded_weight_bytes: options.max_decoded_weight_bytes - decoded_bytes
		max_gpu_weight_bytes:     options.max_gpu_weight_bytes - gpu_bytes
	}
}

// Resolve a model weight. GGUF places the innermost dimension first.
fn (g &Gguf) tensor_info(name string, expected []int) !TensorInfo {
	info := g.tensors[name] or { return error('missing tensor ${name}') }
	if info.shape != expected {
		return error('invalid shape for ${name}: expected ${expected}, got ${info.shape}')
	}
	if info.kind.is_auxiliary() {
		return error('GGML type ${info.kind} cannot be used as model weights for ${name}')
	}
	return info
}

fn (info TensorInfo) bytes(offset u64, size u64) ![]u8 {
	if offset > info.size || size > info.size - offset || size > max_int {
		return error('GGUF tensor slice exceeds the supported byte range')
	}
	return unsafe { (info.data + (info.offset + offset)).vbytes(int(size)) }
}

fn (g &Gguf) vector(name string, cols int) ![]f32 {
	info := g.tensor_info(name, [cols])!
	data := info.bytes(0, info.size)!
	mut values := []f32{len: cols}
	decode_weights(data, info.kind, mut values)
	return values
}

fn (g &Gguf) matrix(name string, rows int, cols int) !&WeightMatrix {
	info := g.tensor_info(name, [cols, rows])!
	mut matrix := load_matrix(info, 0, info.size, rows, cols)!
	matrix.name = name
	matrix.scales = info.matrix_scales(rows, 0)
	if !isnil(g.offload) {
		mut layout := g.offload
		layout.matrices << matrix
	}
	return matrix
}

fn (g &Gguf) expert_matrices(name string, rows int, cols int, count int) ![]&WeightMatrix {
	info := g.tensor_info(name, [cols, rows, count])!
	stride := info.size / u64(count)
	mut matrices := []&WeightMatrix{cap: count}
	for i in 0 .. count {
		mut matrix := load_matrix(info, u64(i) * stride, stride, rows, cols)!
		matrix.name = name
		matrix.expert = i
		matrix.scales = info.matrix_scales(rows, i)
		if !isnil(g.offload) {
			mut layout := g.offload
			layout.matrices << matrix
		}
		matrices << matrix
	}
	return matrices
}

fn load_matrix(info TensorInfo, offset u64, size u64, rows int, cols int) !&WeightMatrix {
	if info.kind.needs_weight_scale() && info.scales.len == 0 {
		return error('GGML type ${info.kind} requires a weight scale')
	}
	if !info.kind.is_quantized() && u64(rows) * u64(cols) > max_int {
		return error('GGUF matrix exceeds the supported decoded element count')
	}
	return matrix_from_weights(info.bytes(offset, size)!, info.kind, rows, cols)
}
