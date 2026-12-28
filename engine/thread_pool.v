module engine

import math
import runtime
import sync
import sync.stdatomic

// Lower threshold enabled by the persistent lock-free worker pool, which avoids
// per-projection OS thread creation and wakes spinning workers in nanoseconds.
const min_elements_per_worker = i64(65_536)
const default_auto_projection_workers = 12
const max_projection_workers = 64
const pool_spin_iterations = 4096

struct PoolJob {
	rows       int
	chunk_rows int
	workers    int
	func       fn (int, int) = unsafe { nil }
}

// ProjectionPool maintains a lazily spawned set of persistent worker threads
// synchronized via cache-line-padded lock-free atomics with dynamic chunk
// work-stealing and brief spin-before-park so back-to-back projections incur
// near-zero wakeup latency while idle servers consume zero CPU.
@[heap]
struct ProjectionPool {
	pool_size int
mut:
	dispatch_mu &sync.Mutex = sync.new_mutex()
	wake_mu     &sync.Mutex = sync.new_mutex()
	wake_cond   &sync.Cond  = unsafe { nil }
	workers     []thread
	job         PoolJob
	started     bool
	// Cache-line-separated atomics prevent false sharing across cores.
	generation u32
	pad0       [60]u8
	next_chunk u32
	pad1       [60]u8
	done_count u32
	pad2       [60]u8
	sleeping   u32
	pad3       [60]u8
	closed     u32
}

fn new_projection_pool(pool_size int) &ProjectionPool {
	n := math.max(1, math.min(pool_size, max_projection_workers))
	wake_mu := sync.new_mutex()
	return &ProjectionPool{
		pool_size: n
		wake_mu:   wake_mu
		wake_cond: sync.new_cond(wake_mu)
	}
}

fn (mut pool ProjectionPool) ensure_started() {
	if pool.started || pool.pool_size <= 1 {
		return
	}
	count := pool.pool_size - 1
	pool.workers = []thread{cap: count}
	for id in 1 .. pool.pool_size {
		pool.workers << spawn projection_pool_worker(mut pool, id)
	}
	pool.started = true
}

@[inline]
fn pool_run_chunks(mut pool ProjectionPool, rows int, chunk_rows int, func fn (int, int)) {
	for {
		chunk := int(stdatomic.fetch_add_u32(&pool.next_chunk, 1))
		row_start := chunk * chunk_rows
		if row_start >= rows {
			return
		}
		row_end := if row_start + chunk_rows < rows { row_start + chunk_rows } else { rows }
		func(row_start, row_end)
	}
}

fn projection_pool_worker(mut pool ProjectionPool, id int) {
	mut seen_gen := u32(0)
	for {
		mut gen := stdatomic.load_u32(&pool.generation)
		if gen == seen_gen {
			// Spin briefly so consecutive matvecs inside a token decode step
			// wake workers without taking a mutex or entering the kernel.
			mut spun := 0
			for spun < pool_spin_iterations {
				if stdatomic.load_u32(&pool.closed) != 0 {
					return
				}
				gen = stdatomic.load_u32(&pool.generation)
				if gen != seen_gen {
					break
				}
				spun++
			}
			if gen == seen_gen {
				pool.wake_mu.lock()
				stdatomic.add_u32(&pool.sleeping, 1)
				for {
					if stdatomic.load_u32(&pool.closed) != 0 {
						stdatomic.sub_u32(&pool.sleeping, 1)
						pool.wake_mu.unlock()
						return
					}
					gen = stdatomic.load_u32(&pool.generation)
					if gen != seen_gen {
						break
					}
					pool.wake_cond.wait()
				}
				stdatomic.sub_u32(&pool.sleeping, 1)
				pool.wake_mu.unlock()
			}
		}
		seen_gen = gen
		if stdatomic.load_u32(&pool.closed) != 0 {
			return
		}
		if id < pool.job.workers {
			pool_run_chunks(mut pool, pool.job.rows, pool.job.chunk_rows, pool.job.func)
			stdatomic.add_u32(&pool.done_count, 1)
		}
	}
}

fn (mut pool ProjectionPool) execute(rows int, requested_workers int, project fn (int, int)) {
	pool.execute_chunks(rows, requested_workers, 0, project)
}

fn (mut pool ProjectionPool) execute_chunks(rows int, requested_workers int, requested_chunk int, project fn (int, int)) {
	if rows <= 0 {
		return
	}
	workers := math.min(math.min(requested_workers, pool.pool_size), rows)
	if workers <= 1 {
		project(0, rows)
		return
	}
	if !pool.dispatch_mu.try_lock() {
		// Another caller is currently dispatching on the persistent pool; fall
		// back cleanly without blocking or risking nested deadlock.
		sync.parallel_for(0, workers, fn [project, rows, workers] (worker int) {
			row_start := worker * rows / workers
			row_end := (worker + 1) * rows / workers
			project(row_start, row_end)
		}, workers: workers)
		return
	}
	defer {
		pool.dispatch_mu.unlock()
	}
	if stdatomic.load_u32(&pool.closed) != 0 {
		project(0, rows)
		return
	}
	pool.ensure_started()
	chunk_rows := if requested_chunk > 0 {
		requested_chunk
	} else if rows <= workers * 4 {
		math.max(1, rows / (workers * 2))
	} else {
		// Keep chunks aligned to 4 rows for 4-row SIMD micro-kernels and cap at
		// 64 rows so straggler cores are absorbed dynamically.
		raw := math.min(64, math.max(4, (rows + workers * 4 - 1) / (workers * 4)))
		((raw + 3) / 4) * 4
	}
	pool.job = PoolJob{
		rows:       rows
		chunk_rows: chunk_rows
		workers:    workers
		func:       project
	}
	stdatomic.store_u32(&pool.next_chunk, 0)
	stdatomic.store_u32(&pool.done_count, 0)
	next_gen := stdatomic.load_u32(&pool.generation) + 1
	stdatomic.store_u32(&pool.generation, next_gen)
	if stdatomic.load_u32(&pool.sleeping) > 0 {
		pool.wake_mu.lock()
		pool.wake_cond.broadcast()
		pool.wake_mu.unlock()
	}
	pool_run_chunks(mut pool, rows, chunk_rows, project)
	expected_done := u32(workers - 1)
	for stdatomic.load_u32(&pool.done_count) < expected_done {
	}
	pool.job = PoolJob{}
}

fn (mut pool ProjectionPool) close() {
	pool.dispatch_mu.lock()
	if stdatomic.load_u32(&pool.closed) != 0 {
		pool.dispatch_mu.unlock()
		return
	}
	stdatomic.store_u32(&pool.closed, 1)
	was_started := pool.started
	if was_started {
		pool.wake_mu.lock()
		pool.wake_cond.broadcast()
		pool.wake_mu.unlock()
	}
	pool.dispatch_mu.unlock()
	if was_started {
		for worker in pool.workers {
			worker.wait()
		}
		pool.workers.clear()
	}
}

fn effective_thread_limit(requested int) int {
	cpus := runtime.nr_cpus()
	if requested > 0 {
		return math.max(1, math.min(requested, max_projection_workers))
	}
	return math.max(1, math.min(cpus, default_auto_projection_workers))
}

fn projection_workers_for(rows int, cols int, thread_limit int) int {
	if rows < 4 || cols <= 0 {
		return 1
	}
	limit := effective_thread_limit(thread_limit)
	if limit <= 1 {
		return 1
	}
	by_work := int((i64(rows) * i64(cols)) / min_elements_per_worker)
	if by_work < 2 {
		return 1
	}
	return math.min(limit, math.min(by_work, rows))
}

fn projection_batch_workers_for(rows int, cols int, batch int, thread_limit int) int {
	if rows < 16 || cols <= 0 || batch <= 0 {
		return 1
	}
	// Avoid waking worker threads for tiny L1-resident weight matrices (such as
	// stories260K) where single-threaded register-blocked GEMM finishes in
	// microseconds, while scaling 1B+ models across all configured cores.
	matrix_elems := i64(rows) * i64(cols)
	if matrix_elems < min_elements_per_worker {
		return 1
	}
	limit := effective_thread_limit(thread_limit)
	if limit <= 1 {
		return 1
	}
	by_work := int((matrix_elems * i64(batch)) / (min_elements_per_worker * 2))
	if by_work < 2 {
		return 1
	}
	return math.min(limit, math.min(by_work, rows / 4))
}
