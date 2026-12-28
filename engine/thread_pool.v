module engine

import math
import runtime
import sync

// Lower threshold enabled by the persistent worker pool, which avoids spawning
// fresh OS threads on every matrix-vector projection.
const min_elements_per_worker = i64(65_536)
const max_projection_workers = 8

struct PoolJob {
	rows    int
	workers int
	func    fn (int, int) = unsafe { nil }
}

// ProjectionPool maintains a fixed set of persistent worker threads synchronized
// by two reusable barriers so CPU matvec projections avoid per-call thread spawns.
@[heap]
struct ProjectionPool {
	pool_size int
	start     &sync.Barrier
	done      &sync.Barrier
mut:
	dispatch_mu &sync.Mutex = sync.new_mutex()
	workers     []thread
	job         PoolJob
	shutdown    bool
	closed      bool
}

fn new_projection_pool(pool_size int) &ProjectionPool {
	n := math.max(1, math.min(pool_size, max_projection_workers))
	mut pool := &ProjectionPool{
		pool_size: n
		start:     sync.new_barrier(n)
		done:      sync.new_barrier(n)
	}
	if n > 1 {
		pool.workers = []thread{cap: n - 1}
		for id in 1 .. n {
			pool.workers << spawn projection_pool_worker(mut pool, id)
		}
	}
	return pool
}

fn projection_pool_worker(mut pool ProjectionPool, id int) {
	for {
		pool.start.wait()
		if pool.shutdown {
			return
		}
		if id < pool.job.workers {
			rows := pool.job.rows
			workers := pool.job.workers
			row_start := id * rows / workers
			row_end := (id + 1) * rows / workers
			if row_start < row_end {
				pool.job.func(row_start, row_end)
			}
		}
		pool.done.wait()
	}
}

fn (mut pool ProjectionPool) execute(rows int, requested_workers int, project fn (int, int)) {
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
	if pool.closed {
		project(0, rows)
		return
	}
	pool.job = PoolJob{
		rows:    rows
		workers: workers
		func:    project
	}
	pool.start.wait()
	row_end := rows / workers
	if row_end > 0 {
		project(0, row_end)
	}
	pool.done.wait()
	pool.job = PoolJob{}
}

fn (mut pool ProjectionPool) close() {
	pool.dispatch_mu.lock()
	if pool.closed {
		pool.dispatch_mu.unlock()
		return
	}
	pool.closed = true
	pool.shutdown = true
	if pool.pool_size > 1 {
		pool.start.wait()
	}
	pool.dispatch_mu.unlock()
	for worker in pool.workers {
		worker.wait()
	}
	pool.workers.clear()
}

fn effective_thread_limit(requested int) int {
	cpus := runtime.nr_cpus()
	limit := if requested > 0 { requested } else { cpus }
	return math.max(1, math.min(limit, max_projection_workers))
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
