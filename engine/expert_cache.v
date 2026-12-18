module engine

// Counts top-k placements for the lifetime of a projector. The initial upload
// and shared experts are excluded. Reset and state restore leave the slots warm.
pub struct ExpertStats {
pub mut:
	gpu_routes     u64
	cpu_routes     u64
	replacements   u64
	uploaded_bytes u64
}

pub fn (context &Context) expert_stats() ExpertStats {
	return context.backend.expert_cache.stats
}

pub fn (batch &BatchContext) expert_stats() ExpertStats {
	return batch.backend.expert_cache.stats
}

// The physical slot keys are the original WeightMatrix pointers used by
// prepare(). Changing their device contents never changes the GGUF mappings.
// A pool belongs to a single layer of a single projector.
@[heap]
struct ExpertPool {
	physical []DenseFfn
mut:
	slot      []int
	frequency []int
	steps     int
	cooldown  int
}

fn new_expert_pool(experts []DenseFfn, count int) &ExpertPool {
	return &ExpertPool{
		physical:  experts[..count].clone()
		slot:      []int{len: experts.len, init: if index < count { index } else { -1 }}
		frequency: []int{len: experts.len}
	}
}

struct ExpertMove {
	outgoing int
	incoming int
}

// The planner seeds dynamic pools with IDs [0, count). Require a lead
// of three selections, age the counters every 32 visits and allow at most
// one complete replacement per four visits to a layer.
fn (mut pool ExpertPool) observe(routes []ExpertRoute) ?ExpertMove {
	if pool.physical.len == 0 || pool.physical.len == pool.slot.len { return none }
	if pool.steps == 32 {
		for mut score in pool.frequency { score /= 2 }
		pool.steps = 0
	}
	pool.steps++
	mut incoming := -1
	for route in routes {
		id := route.id
		pool.frequency[id]++
		if pool.slot[id] < 0 && (incoming < 0 || pool.frequency[id] > pool.frequency[incoming]) {
			incoming = id
		}
	}
	if pool.cooldown > 0 {
		pool.cooldown--
		return none
	}
	if incoming < 0 || pool.frequency[incoming] < 3 { return none }
	mut victim := -1
	for id, slot in pool.slot {
		if slot >= 0 && (victim < 0 || pool.frequency[id] < pool.frequency[victim]) {
			victim = id
		}
	}
	if victim < 0 || pool.frequency[incoming] < pool.frequency[victim] + 3 { return none }
	pool.cooldown = 3
	return ExpertMove{ outgoing: victim, incoming: incoming }
}

struct ExpertCache {
	dynamic bool
mut:
	by_tensor map[string]&ExpertPool
	stats     ExpertStats
}

fn (mut cache ExpertCache) pool_for(experts []DenseFfn, count int) &ExpertPool {
	first := experts[0]
	if pool := cache.by_tensor[first.up.name] { return pool }
	pool := new_expert_pool(experts, count)
	if !isnil(first.gate) { cache.by_tensor[first.gate.name] = pool }
	cache.by_tensor[first.up.name] = pool
	cache.by_tensor[first.down.name] = pool
	return pool
}

// Return only the physical key. Scales and adapter indexing still use the
// original logical matrix in ProjectorHandle.project_weight and project.
fn (cache &ExpertCache) resident(weight &WeightMatrix) ?&WeightMatrix {
	pool := cache.by_tensor[weight.name] or { return none }
	slot := pool.slot[weight.expert]
	if slot < 0 { return none }
	physical := pool.physical[slot]
	if weight.name == physical.up.name { return physical.up }
	if weight.name == physical.down.name { return physical.down }
	return physical.gate
}

fn (mut handle ProjectorHandle) route_experts(experts []DenseFfn, routes []ExpertRoute) ! {
	mut cache := &handle.expert_cache
	plan := handle.plan or {
		if handle.projector is CpuProjector {
			cache.stats.cpu_routes += u64(routes.len)
		} else {
			cache.stats.gpu_routes += u64(routes.len)
		}
		return
	}
	if experts[0].up.name !in plan.tensors {
		cache.stats.cpu_routes += u64(routes.len)
		return
	}
	if !cache.dynamic {
		for route in routes {
			if route.id in plan.experts {
				cache.stats.gpu_routes++
			} else {
				cache.stats.cpu_routes++
			}
		}
		return
	}
	mut pool := cache.pool_for(experts, plan.experts.len)
	if move := pool.observe(routes) {
		bytes := pool.replace(move, experts[move.incoming], mut handle.projector)!
		cache.stats.uploaded_bytes += bytes
		cache.stats.replacements++
	}
	for route in routes {
		if pool.slot[route.id] >= 0 { cache.stats.gpu_routes++ } else { cache.stats.cpu_routes++ }
	}
}

fn (mut pool ExpertPool) replace(move ExpertMove, incoming &DenseFfn, mut device ProjectionDevice) !u64 {
	slot := pool.slot[move.outgoing]
	prev := pool.physical[slot]
	// Invalidate first. If any write fails the error reaches decode, and a
	// later reset cannot route through a partially overwritten expert.
	pool.slot[move.outgoing] = -1
	mut bytes := u64(0)
	if !isnil(prev.gate) {
		bytes += replace_matrix(prev.gate, incoming.gate, mut device)!
	}
	bytes += replace_matrix(prev.up, incoming.up, mut device)!
	bytes += replace_matrix(prev.down, incoming.down, mut device)!
	pool.slot[move.incoming] = slot
	return bytes
}

fn replace_matrix(slot &WeightMatrix, weight &WeightMatrix, mut device ProjectionDevice) !u64 {
	if slot.name != weight.name || slot.rows != weight.rows || slot.cols != weight.cols
		|| slot.kind != weight.kind || slot.packed.len != weight.packed.len {
		return error('incompatible expert buffer for ${weight.name}')
	}
	data := if weight.kind.is_quantized() {
		weight.packed
	} else {
		values := weight.dense.data.data
		if values.len > max_int / int(sizeof(f32)) {
			return error('expert matrix exceeds the transfer limit')
		}
		unsafe { values.data.vbytes(values.len * int(sizeof(f32))) }
	}
	device.overwrite_expert(slot, data) or {
		return error('updating ${weight.name} for expert ${weight.expert}: ${err}')
	}
	return u64(data.len)
}

fn (mut cpu CpuProjector) overwrite_expert(_ &WeightMatrix, _ []u8) ! {
	return error('no GPU expert slots on CPU')
}
