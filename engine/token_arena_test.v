module engine

struct TokenScratchState {
mut:
	logit_sum f32
	buf_ptr   voidptr
}

fn test_token_arena_bounded_decode_steps() {
	mut token_arena := TokenArena.new(32 * 1024)
	defer {
		token_arena.free()
	}
	mut state := TokenScratchState{}
	mut initial_cap := 0
	for step in 0 .. 128 {
		token_arena.run_token(mut state, fn (mut s TokenScratchState) {
			logits := []f32{len: 512, init: f32(index) * f32(0.01)}
			s.logit_sum += logits[511]
		})
		if step == 0 {
			assert token_arena.used() > 0
			initial_cap = token_arena.capacity()
		}
		token_arena.reset()
		assert token_arena.used() == 0
	}
	assert token_arena.capacity() == initial_cap
	assert state.logit_sum > f32(600.0)
}

fn test_token_arena_temp_scope_reclaims() {
	mut token_arena := TokenArena.new(32 * 1024)
	defer {
		token_arena.free()
	}
	mut state := TokenScratchState{}
	token_arena.run_token(mut state, fn (mut s TokenScratchState) {
		base := []f32{len: 64, init: f32(index)}
		s.buf_ptr = base.data
	})
	assert token_arena.owns(state.buf_ptr)
	baseline := token_arena.used()

	token_arena.temp_scope(mut state, fn (mut s TokenScratchState) {
		tmp := []f32{len: 512, init: f32(index)}
		s.logit_sum = tmp[511]
	})
	assert state.logit_sum == f32(511.0)
	assert token_arena.used() == baseline
}
