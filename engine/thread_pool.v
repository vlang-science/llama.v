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

// ProjectionPool maintains a lazily spawned set of persistent worker threads
// synchronized via dedicated V channels so CPU matvec projections avoid
// per-call thread spawns while tiny or GPU-only models spawn zero threads.
@[heap]
struct ProjectionPool {
	pool_size int
mut:
	dispatch_mu &sync.Mutex = sync.new_mutex()
	work_chs    []chan bool
	done_ch     chan bool
	workers     []thread
	job         PoolJob
	started     bool
	closed      bool
}

fn new_projection_pool(pool_size int) &ProjectionPool {
	n := math.max(1, math.min(pool_size, max_projection_workers))
	return &ProjectionPool{
		pool_size: n
	}
}

fn (mut pool ProjectionPool) ensure_started() {
	if pool.started || pool.pool_size <= 1 {
		return
	}
	count := pool.pool_size - 1
	pool.work_chs = []chan bool{cap: count}
	pool.done_ch = chan bool{cap: count}
	pool.workers = []thread{cap: count}
	for id in 1 .. pool.pool_size {
		ch := chan bool{cap: 1}
		pool.work_chs << ch
		pool.workers << spawn projection_pool_worker(mut pool, id, ch)
	}
	pool.started = true
}

fn projection_pool_worker(mut pool ProjectionPool, id int, work_ch chan bool) {
	for {
		run := <-work_ch or { return }
		if !run {
			return
		}
		rows := pool.job.rows
		workers := pool.job.workers
		if id < workers {
			row_start := id * rows / workers
			row_end := (id + 1) * rows / workers
			if row_start < row_end {
				pool.job.func(row_start, row_end)
			}
		}
		pool.done_ch <- true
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
	pool.ensure_started()
	pool.job = PoolJob{
		rows:    rows
		workers: workers
		func:    project
	}
	for id in 1 .. workers {
		pool.work_chs[id - 1] <- true
	}
	row_end := rows / workers
	if row_end > 0 {
		project(0, row_end)
	}
	for _ in 1 .. workers {
		_ := <-pool.done_ch
	}
	pool.job = PoolJob{}
}

fn (mut pool ProjectionPool) close() {
	pool.dispatch_mu.lock()
	if pool.closed {
		pool.dispatch_mu.unlock()
		return
	}
	pool.closed = true
	was_started := pool.started
	if was_started {
		for ch in pool.work_chs {
			ch <- false
		}
	}
	pool.dispatch_mu.unlock()
	if was_started {
		for worker in pool.workers {
			worker.wait()
		}
		pool.workers.clear()
		pool.work_chs.clear()
	}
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
