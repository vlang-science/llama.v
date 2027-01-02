module engine

import arena

// TokenArena wraps V's standard library `vlib/arena` for per-token scratch
// allocations during autoregressive decoding without transient heap/GC pressure.
@[noinit]
pub struct TokenArena {
mut:
	backing arena.Arena
}

// TokenArena.new allocates a reusable per-token scratch arena backed by `vlib/arena`.
// Release resources with `free()` when the inference session closes.
pub fn TokenArena.new(chunk_size int) TokenArena {
	size := if chunk_size > 0 { chunk_size } else { 64 * 1024 }
	return TokenArena{
		backing: arena.new(chunk_size: size)
	}
}

// run_token executes `work(mut ctx)` while this token arena is active on the current thread.
// Call `reset()` between generated tokens to reuse committed chunks with zero heap growth.
pub fn (mut a TokenArena) run_token[T](mut ctx T, work fn (mut T)) {
	a.backing.push()
	defer {
		a.backing.pop()
	}
	work(mut ctx)
}

// temp_scope executes `work(mut ctx)` inside a nested temporary arena mark and
// immediately reclaims scratch allocations when the scope returns.
pub fn (mut a TokenArena) temp_scope[T](mut ctx T, work fn (mut T)) {
	mark := a.backing.temp_begin()
	a.backing.push()
	defer {
		a.backing.pop()
		a.backing.temp_end(mark)
	}
	work(mut ctx)
}

// used returns the bytes currently allocated in the token scratch arena.
pub fn (a &TokenArena) used() int {
	return a.backing.used()
}

// capacity returns the committed capacity of the token scratch arena in bytes.
pub fn (a &TokenArena) capacity() int {
	return a.backing.capacity()
}

// owns reports whether `ptr` points inside this token scratch arena.
pub fn (a &TokenArena) owns(ptr voidptr) bool {
	return a.backing.owns(ptr)
}

// reset reclaims all per-token scratch allocations while retaining one chunk for reuse.
pub fn (mut a TokenArena) reset() {
	a.backing.reset()
}

// free releases all memory owned by the token scratch arena.
pub fn (mut a TokenArena) free() {
	a.backing.free()
}
