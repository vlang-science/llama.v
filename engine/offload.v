module engine

import math

// Vulkan 1.0 guarantees at least this much range per storage buffer.
const packed_buffer_limit = 128 * 1024 * 1024

// Device memory is sampled after creating the driver context and loading the
// kernels. Only future allocations are charged against the remaining bytes.
struct DeviceMemory {
	backend      Backend
	total        u64
	available    u64
	estimate     string
	ceiling_only bool
	max_buffer   u64 = max_u64
	extra_bytes  u64
}

// Q/K/V and gate/up projections often use identical activations. Compare the
// bytes, since the caller can also reuse a slice while changing its contents.
struct UploadedInput {
mut:
	data []u8
}

fn (mut previous UploadedInput) needs_upload(bytes []u8) bool {
	if previous.data == bytes {
		return false
	}
	// A failed copy must invalidate the old snapshot too.
	previous.data.clear()
	return true
}

fn (mut previous UploadedInput) remember(bytes []u8) {
	previous.data << bytes
}

interface ProjectionDevice {
	device_memory() !DeviceMemory
mut:
	project(weight &WeightMatrix, input []f32, options ProjectionOptions) ![]f32
	close()
	prepare(plan &OffloadPlan, matrices []&WeightMatrix) !
	overwrite_expert(slot &WeightMatrix, data []u8) !
	run_attention(call &AttentionCall) ![]f32
}

struct ProjectionSize {
	name           string
	cols           int
	rows           int
	kind           WeightKind
	bytes          u64
	largest_buffer u64
	experts        int
}

@[heap]
struct OffloadLayout {
	backend      Backend
	requested    int
	budget       u64
	total        u64
	blocks       [][]ProjectionSize
	output       []ProjectionSize
	cpu_experts  bool
	expert_count int
	selected     ?[]int
	kv_type      GpuKvType
mut:
	attention_shapes map[string]AttentionShape
	positions        int
	expert_limit     int
	matrices         []&WeightMatrix
	pending          &PendingOffload = unsafe { nil }
}

@[heap]
struct PendingOffload {
	plan OffloadPlan
mut:
	device ProjectionDevice
}

// A plan belongs to one projector. Contexts may have different amounts of free VRAM.
struct OffloadPlan {
	memory DeviceMemory
mut:
	gpu_layers  int
	gpu_bytes   u64
	inputs      map[int]bool
	outputs     map[int]bool
	tensors     map[string]bool
	has_packed  bool
	experts     map[int]bool
	allocations int
	attention   AttentionPlan
}

fn new_offload_layout(g &Gguf, layers int, requested int, options ModelOptions) !&OffloadLayout {
	if requested < -1 || requested > layers {
		return error('--n-gpu-layers must be auto or between 0 and ${layers}')
	}
	mut blocks := [][]ProjectionSize{len: layers}
	mut output := []ProjectionSize{}
	mut total := u64(0)
	mut cpu_experts := false
	mut expert_count := 0
	for name, info in g.tensors {
		if info.kind.is_auxiliary() {
			continue
		}
		// Dense weights use VTL F32 storage. Packed matrices alias the GGUF mapping.
		conv := name.ends_with('.ssm_conv1d.weight') || name.ends_with('.shortconv.conv.weight')
		bytes := if info.shape.len > 1 && !conv && info.kind.is_quantized() {
			info.size
		} else {
			if info.count > max_u64 / sizeof(f32) {
				return error('weight size overflow for ${name}')
			}
			info.count * sizeof(f32)
		}
		if bytes > max_u64 - total {
			return error('model weight size overflow')
		}
		total += bytes
		if info.shape.len !in [2, 3] || conv {
			continue
		}
		routed := info.shape.len == 3 && name.ends_with('_exps.weight')
		if routed {
			if info.shape[2] < 1 || info.shape[2] > 256 || (expert_count != 0 && expert_count != info.shape[2]) {
				return error('inconsistent expert counts in GGUF')
			}
			expert_count = info.shape[2]
			if options.cpu_moe {
				cpu_experts = true
				continue
			}
		}
		// Each expert is a separate upload. Group its gate, up and down by expert ID.
		count := if info.shape.len == 3 { info.shape[2] } else { 1 }
		matrix := ProjectionSize{
			name:           name
			cols:           info.shape[0]
			rows:           info.shape[1]
			kind:           info.kind
			bytes:          bytes
			largest_buffer: bytes / u64(count)
			experts:        if routed { count } else { 0 }
		}
		if name.starts_with('blk.') {
			index := name[4..].all_before('.').int()
			if index < 0 || index >= layers {
				return error('invalid transformer layer for ${name}')
			}
			blocks[index] << matrix
		} else if name == 'output.weight' || (name == 'token_embd.weight' && 'output.weight' !in g.tensors) {
			output << matrix
		}
	}
	if options.dynamic_experts && options.gpu_experts != none {
		return error('dynamic expert placement cannot be combined with a fixed selection')
	}
	selected := if options.dynamic_experts { ?[]int([]int{}) } else { options.gpu_experts }
	if ids := selected {
		if options.cpu_moe || requested == 0 || expert_count == 0 {
			return error('--gpu-experts requires an MoE model with GPU layers and cannot be combined with --cpu-moe')
		}
		mut seen := map[int]bool{}
		for id in ids {
			if id < 0 || id >= expert_count || id in seen {
				return error('invalid or duplicate GPU expert ID ${id}, expected 0..${expert_count - 1}')
			}
			seen[id] = true
		}
	}
	return &OffloadLayout{
		selected:     selected
		kv_type:      options.gpu_kv_type or { options.host_kv_type }
		expert_count: expert_count
		expert_limit: expert_count
		backend:      if options.backend == .cpu && requested != 0 { .gpu } else { options.backend }
		requested:    requested
		budget:       options.max_gpu_weight_bytes
		total:        total
		blocks:       blocks
		output:       output
		cpu_experts:  cpu_experts
	}
}

fn (mut plan OffloadPlan) add(projection ProjectionSize) ! {
	memory := plan.memory
	copies := if projection.experts > 0 { plan.experts.len } else { 1 }
	if copies == 0 { return }
	mut rows := projection.rows
	mut largest := projection.largest_buffer
	if memory.backend == .vulkan && projection.kind.is_quantized() {
		// The packed Vulkan kernel binds one row-aligned shard at a time.
		row_bytes := largest / u64(rows)
		if row_bytes == 0 || row_bytes > packed_buffer_limit {
			return error('${projection.name} exceeds the Vulkan packed row limit')
		}
		rows = math.min(rows, packed_buffer_limit / int(row_bytes))
		largest = u64(rows) * row_bytes
		if projection.rows % rows != 0 {
			plan.outputs[projection.rows % rows] = true
		}
	}
	if largest > memory.max_buffer || (memory.backend == .vulkan && largest > max_int) {
		return error('${projection.name} needs a ${largest}-byte buffer exceeding the backend limit')
	}
	// Q4_1/Q5_1 also upload the Q8_1 scale and scaled sum for each block.
	cols := projection.cols
	plan.inputs[cols] = true
	if projection.kind in [.q4_1, .q5_1] {
		if cols > max_int - 2 * (cols / quant_block_size) {
			return error('activation buffer size overflow')
		}
		plan.inputs[cols + 2 * (cols / quant_block_size)] = true
	}
	plan.outputs[rows] = true
	plan.has_packed = plan.has_packed || projection.kind.is_quantized()
	plan.tensors[projection.name] = true
	plan.allocations += copies * (1 + (projection.rows - 1) / rows)
	plan.gpu_bytes += if projection.experts > 0 {
		projection.largest_buffer * u64(copies)
	} else {
		projection.bytes
	}
}

fn max_vector_bytes(lengths map[int]bool) uint {
	mut largest := 0
	for length, _ in lengths {
		largest = math.max(largest, length)
	}
	return uint(largest) * sizeof(f32)
}

fn vector_bytes(lengths map[int]bool) u64 {
	mut bytes := u64(0)
	for length, _ in lengths {
		bytes += u64(length) * sizeof(f32)
	}
	return bytes
}

fn (plan &OffloadPlan) workspace_bytes() u64 {
	if plan.tensors.len == 0 {
		return 0
	}
	if plan.memory.backend in [.metal, .opencl] {
		return u64(max_vector_bytes(plan.inputs)) + u64(max_vector_bytes(plan.outputs)) + plan.memory.extra_bytes
	}
	return vector_bytes(plan.inputs) + vector_bytes(plan.outputs) + plan.memory.extra_bytes
}

fn (plan &OffloadPlan) check_fit(budget u64) ! {
	if plan.gpu_bytes > budget {
		return error('GPU weights need ${plan.gpu_bytes} bytes, --gpu-budget-mib allows ${budget} bytes')
	}
	// Leave room for allocator granularity, driver temporaries and changes in
	// device usage. A heap capacity is a weaker signal than a measured free count.
	available := plan.memory.available
	headroom := if plan.memory.estimate == '' { available / 20 } else { available / 5 }
	usable := available - headroom
	if plan.memory.backend == .vulkan {
		// Vulkan 1.0 guarantees 4096 allocations. Leave space for VTL temporaries.
		if plan.allocations + plan.inputs.len + plan.outputs.len + plan.attention.buffers.len + 16 > 4096 {
			return error('too many Vulkan allocations, reduce --gpu-experts')
		}
	}
	workspace := plan.workspace_bytes() + plan.attention.total_bytes()
	if workspace > usable || plan.gpu_bytes > usable - workspace {
		return error('GPU weights need ${plan.gpu_bytes} bytes plus ${workspace} buffer bytes, ${usable} bytes usable after reserving ${headroom} bytes')
	}
}

fn (layout &OffloadLayout) candidate(memory DeviceMemory, count int, include_output bool, ids []int) !OffloadPlan {
	mut plan := OffloadPlan{ memory: memory, gpu_layers: count, attention: AttentionPlan{ kv_type: layout.kv_type } }
	for id in ids { plan.experts[id] = true }
	for block in layout.blocks[layout.blocks.len - count..] {
		for projection in block {
			plan.add(projection)!
			if shape := layout.attention_shapes[projection.name] {
				plan.attention.add(projection.name, shape, layout.positions, memory)!
			}
		}
	}
	if include_output && count == layout.blocks.len {
		for projection in layout.output {
			plan.add(projection)!
		}
	}
	plan.check_fit(layout.budget)!
	return plan
}

fn (layout &OffloadLayout) fit(memory DeviceMemory, limit int, include_output bool) !OffloadPlan {
	default_ids := if layout.cpu_experts {
		[]int{}
	} else {
		[]int{len: layout.expert_count, init: index}
	}
	ids := layout.selected or { default_ids }
	mut count := if limit == -1 { layout.blocks.len } else { limit }
	for count > 0 {
		mut plan := layout.candidate(memory, count, false, ids) or {
			if layout.requested != -1 {
				return error('--n-gpu-layers ${count}: ${err}. Choose fewer layers or auto')
			}
			count--
			continue
		}
		if include_output && count == layout.blocks.len {
			// A tied or very large vocabulary head must not displace a requested block.
			plan = layout.candidate(memory, count, true, ids) or { plan }
		}
		if ids.len == 0 && layout.selected != none {
			// Reserve full attention and shared projections first. Balance expert
			// residency across blocks without changing the learned top-k router.
			mut low, mut high := 0, layout.expert_limit
			with_head := layout.output.len > 0 && layout.output[0].name in plan.tensors
			for low < high {
				mid := low + (high - low + 1) / 2
				candidate := layout.candidate(memory, count, with_head, default_ids[..mid]) or {
					high = mid - 1
					continue
				}
				low = mid
				plan = candidate
			}
		}
		return plan
	}
	return OffloadPlan{ memory: memory }
}

fn (mut layout OffloadLayout) start(limit int, include_output bool) ! {
	if limit == 0 {
		return
	}
	$if !vulkan ?&& !cuda_driver ?&& !metal ?&& !opencl ? {
		if layout.backend == .gpu && layout.requested == -1 {
			return
		}
	}
	mut device := new_projector(layout.backend) or {
		if layout.requested == -1 && is_allocation_error(err.msg()) {
			eprintln('llama-v: GPU initialization ran out of memory, using CPU: ${err}')
			return
		}
		return err
	}
	memory := device.device_memory() or {
		device.close()
		return err
	}
	plan := layout.fit(memory, limit, include_output) or {
		device.close()
		return err
	}
	layout.pending = &PendingOffload{ device: device, plan: plan }
}

fn (mut layout OffloadLayout) close_pending() {
	if !isnil(layout.pending) {
		layout.pending.device.close()
		layout.pending = unsafe { nil }
	}
}

fn (plan &OffloadPlan) uses_gpu(weight &WeightMatrix) bool {
	return weight.name in plan.tensors && (!weight.name.ends_with('_exps.weight') || weight.expert in plan.experts)
}

fn (mut layout OffloadLayout) acquire_context(positions int) !(ProjectionDevice, OffloadPlan) {
	layout.expert_limit = layout.expert_count
	if layout.attention_shapes.len > 0 {
		if positions == 0 { return error('--gpu-attention requires a single causal context') }
		layout.positions = positions
		if !isnil(layout.pending) {
			first := layout.pending
			memory := first.device.device_memory() or {
				layout.close_pending()
				return err
			}
			plan := layout.fit(memory, layout.requested, true) or {
				layout.close_pending()
				return err
			}
			layout.pending = &PendingOffload{ device: first.device, plan: plan }
		}
	}
	return layout.acquire()
}

fn (mut layout OffloadLayout) acquire() !(ProjectionDevice, OffloadPlan) {
	if isnil(layout.pending) {
		layout.start(layout.requested, true)!
	}
	for !isnil(layout.pending) {
		mut pending := layout.pending
		layout.pending = unsafe { nil }
		plan := pending.plan
		if plan.gpu_layers == 0 {
			pending.device.close()
			return CpuProjector{}, plan
		}
		pending.device.prepare(&plan, layout.matrices) or {
			pending.device.close()
			auto_experts := if ids := layout.selected {
				ids.len == 0 && plan.experts.len > 0
			} else {
				false
			}
			if (!auto_experts && layout.requested != -1) || !is_allocation_error(err.msg()) {
				return error('preparing ${plan.gpu_layers} GPU layers: ${err}. Try fewer --n-gpu-layers or auto')
			}
			// The free-memory snapshot can race another process. Discard the
			// entire partial cache before retrying, never a partially decoded token.
			eprintln('llama-v: GPU allocation failed, reducing offload: ${err}')
			if auto_experts {
				layout.expert_limit = plan.experts.len / 2
				layout.start(plan.gpu_layers, true)!
				continue
			}
			had_output := layout.output.len > 0 && layout.output[0].name in plan.tensors
			layout.start(if had_output { plan.gpu_layers } else { plan.gpu_layers - 1 }, false)!
			continue
		}
		return pending.device, plan
	}
	return CpuProjector{}, OffloadPlan{}
}

fn is_allocation_error(message string) bool {
	return message.contains('CUDA_ERROR_OUT_OF_MEMORY') || message.contains('vkAllocateMemory failed')
		|| message.contains('Metal could not allocate') || (message.contains('OpenCL allocate')
		&& (message.contains('status -4)') || message.contains('status -5)')))
}

fn (cache &KvCache) storage_bytes() u64 {
	mut elements := u64(cache.keys.len) + u64(cache.values.len) + u64(cache.rollback.base.len) +
		u64(cache.rollback.steps.len)
	for state in cache.recurrent {
		elements += u64(state.history.len) + u64(state.memory.len)
	}
	return elements * sizeof(f32) + u64(cache.packed.len) * sizeof(u32)
}

fn offload_mib(bytes u64) string {
	return '${f64(bytes) / (1024 * 1024):.2f} MiB'
}

fn (layout &OffloadLayout) report(arch string, plan &OffloadPlan, cache_bytes u64, host_type GpuKvType) {
	layers := layout.blocks.len
	memory := plan.memory
	hybrid := plan.gpu_layers > 0 && (plan.gpu_layers < layers || plan.experts.len < layout.expert_count
		|| (layout.output.len > 0 && layout.output[0].name !in plan.tensors))
	active_backend := if plan.gpu_layers == 0 { Backend.cpu } else { memory.backend }
	eprintln('Model: ${arch}\nBackend: ${active_backend}')
	if memory.backend != .cpu {
		eprintln('GPU memory total: ${offload_mib(memory.total)}')
		source := if memory.estimate == '' { '' } else { ' (${memory.estimate})' }
		label := if memory.ceiling_only { 'ceiling' } else { 'available' }
		eprintln('GPU memory ${label}: ${offload_mib(memory.available)}${source}')
	}
	eprintln('Model weights: ${offload_mib(layout.total)}')
	eprintln('GPU layers: ${plan.gpu_layers}/${layers}\nCPU layers: ${layers - plan.gpu_layers}/${layers}')
	eprintln('GPU weights: ${offload_mib(plan.gpu_bytes)}\nCPU weights: ${offload_mib(layout.total - plan.gpu_bytes)}')
	if layout.output.len > 0 {
		output := if layout.output[0].name in plan.tensors { 'GPU' } else { 'CPU' }
		eprintln('Output projection: ${output}')
	}
	eprintln('KV cache + recurrent state (CPU): ${offload_mib(cache_bytes)} (KV ${host_type.label()})')
	eprintln('Compute buffers (GPU, estimated): ${offload_mib(plan.workspace_bytes())}')
	if plan.attention.buffers.len > 0 {
		eprintln('GPU attention: ${plan.attention.buffers.len} layers, KV cache: ${offload_mib(plan.attention.kv_bytes)} (${plan.attention.kv_type.label()}), workspace: ${offload_mib(plan.attention.workspace_bytes())}')
	}
	if layout.expert_count > 0 && !layout.cpu_experts {
		eprintln('GPU experts per offloaded MoE layer: ${plan.experts.len}/${layout.expert_count}')
	}
	if layout.cpu_experts {
		eprintln('Routed experts: CPU')
	}
	eprintln('Hybrid inference: ${if hybrid { 'enabled' } else { 'disabled' }}')
}
