module server

import engine
import math
import sync
import time

// GenerationRequest describes parameters for a single completion or chat generation.
pub struct GenerationRequest {
pub mut:
	prompt       string
	n_predict    int = 128
	sampling     engine.SamplerOptions
	stop         []string
	grammar      string
	json_schema  string
	cache_prompt bool = true
}

// GenerationTimings mirrors llama.cpp server timings with prefix KV cache metrics.
pub struct GenerationTimings {
pub:
	cache_n                int
	prompt_n               int
	prompt_ms              f64
	prompt_per_token_ms    f64
	prompt_per_second      f64
	predicted_n            int
	predicted_ms           f64
	predicted_per_token_ms f64
	predicted_per_second   f64
}

// GenerationOutcome summarizes a completed generation request.
pub struct GenerationOutcome {
pub:
	content          string
	finish_reason    string
	stop_type        string
	stopping_word    string
	prompt_tokens    int
	tokens_cached    int
	tokens_evaluated int
	tokens_predicted int
	timings          GenerationTimings
}

// SlotStatus reports observable state for one KV cache slot on GET /slots.
pub struct SlotStatus {
pub:
	id            int
	is_processing bool
	n_ctx         int
	n_past        int
	cached_tokens int
	prefix_hits   u64
	tokens_reused u64
}

// ServerMetrics holds cumulative server counters exposed on GET /metrics.
pub struct ServerMetrics {
pub mut:
	requests_total            u64
	requests_failed           u64
	requests_processing       int
	prompt_tokens_total       u64
	prompt_eval_ms_total      f64
	predicted_tokens_total    u64
	predicted_ms_total        f64
	prefix_cache_hits         u64
	prefix_cache_misses       u64
	prefix_tokens_saved       u64
	embeddings_requests_total u64
}

@[heap]
struct InferenceSlot {
	id    int
	n_ctx int
mut:
	ctx           &engine.Context
	cached_tokens []int
	busy          bool
	prefix_hits   u64
	tokens_reused u64
}

struct SlotPool {
mut:
	mu    &sync.Mutex = sync.new_mutex()
	cond  &sync.Cond  = unsafe { nil }
	slots []&InferenceSlot
}

fn new_slot_pool(mut model engine.Model, n_parallel int, ctx_size int) !&SlotPool {
	count := math.max(1, n_parallel)
	mut mu := sync.new_mutex()
	mut pool := &SlotPool{
		mu:    mu
		cond:  sync.new_cond(mu)
		slots: []&InferenceSlot{cap: count}
	}
	for i in 0 .. count {
		ctx := model.new_context(ctx_size) or {
			for mut s in pool.slots {
				s.ctx.close()
			}
			return err
		}
		pool.slots << &InferenceSlot{
			id:    i
			n_ctx: ctx_size
			ctx:   ctx
		}
	}
	return pool
}

fn (mut pool SlotPool) acquire_best_slot(prompt_tokens []int, cache_prompt bool) &InferenceSlot {
	pool.mu.lock()
	defer {
		pool.mu.unlock()
	}
	for {
		mut best_idx := -1
		mut best_prefix := -1
		for i, slot in pool.slots {
			if slot.busy {
				continue
			}
			prefix := if cache_prompt {
				common_prefix_len(slot.cached_tokens, prompt_tokens)
			} else {
				0
			}
			if best_idx == -1 || prefix > best_prefix {
				best_idx = i
				best_prefix = prefix
			}
		}
		if best_idx >= 0 {
			pool.slots[best_idx].busy = true
			return pool.slots[best_idx]
		}
		pool.cond.wait()
	}
}

fn (mut pool SlotPool) release_slot(mut slot InferenceSlot) {
	pool.mu.lock()
	slot.busy = false
	pool.cond.signal()
	pool.mu.unlock()
}

fn (mut pool SlotPool) statuses() []SlotStatus {
	pool.mu.lock()
	defer {
		pool.mu.unlock()
	}
	mut result := []SlotStatus{cap: pool.slots.len}
	for slot in pool.slots {
		result << SlotStatus{
			id:            slot.id
			is_processing: slot.busy
			n_ctx:         slot.n_ctx
			n_past:        slot.ctx.position()
			cached_tokens: slot.cached_tokens.len
			prefix_hits:   slot.prefix_hits
			tokens_reused: slot.tokens_reused
		}
	}
	return result
}

fn (mut pool SlotPool) close() {
	pool.mu.lock()
	defer {
		pool.mu.unlock()
	}
	for mut slot in pool.slots {
		slot.ctx.close()
	}
	pool.slots.clear()
}

// common_prefix_len returns the number of leading identical tokens shared by a and b.
pub fn common_prefix_len(a []int, b []int) int {
	limit := math.min(a.len, b.len)
	mut i := 0
	for i < limit && a[i] == b[i] {
		i++
	}
	return i
}

// StopMatcher incrementally buffers only bytes that could complete a stop string,
// emitting safe text chunks immediately during SSE streaming.
struct StopMatcher {
	stops   []string
	max_len int
mut:
	pending string
	matched bool
	word    string
}

fn new_stop_matcher(stops []string) StopMatcher {
	mut clean := []string{cap: stops.len}
	mut max_len := 0
	for s in stops {
		if s.len > 0 {
			clean << s
			if s.len > max_len {
				max_len = s.len
			}
		}
	}
	return StopMatcher{
		stops:   clean
		max_len: max_len
	}
}

fn (mut m StopMatcher) push(piece string) (string, bool) {
	if m.stops.len == 0 {
		return piece, false
	}
	m.pending += piece
	mut earliest_idx := -1
	mut earliest_word := ''
	for s in m.stops {
		if idx := m.pending.index(s) {
			if earliest_idx == -1 || idx < earliest_idx {
				earliest_idx = idx
				earliest_word = s
			}
		}
	}
	if earliest_idx >= 0 {
		emit := m.pending[..earliest_idx]
		m.pending = ''
		m.matched = true
		m.word = earliest_word
		return emit, true
	}
	// Keep at most max_len - 1 trailing bytes that could start a stop sequence,
	// without splitting a UTF-8 codepoint boundary.
	keep := m.max_len - 1
	if m.pending.len <= keep {
		return '', false
	}
	mut cut := m.pending.len - keep
	for cut > 0 && (m.pending[cut] & 0xc0) == 0x80 {
		cut--
	}
	if cut <= 0 {
		return '', false
	}
	emit := m.pending[..cut]
	m.pending = m.pending[cut..]
	return emit, false
}

fn (mut m StopMatcher) flush() string {
	out := m.pending
	m.pending = ''
	return out
}

fn (mut s LlamaServer) run_generation(req GenerationRequest, on_piece fn (string) !) !GenerationOutcome {
	prompt_tokens := s.model.tokenize(req.prompt, s.ctx_size)!
	if prompt_tokens.len == 0 {
		return error('prompt produced zero tokens')
	}
	if prompt_tokens.len > s.ctx_size {
		return error('prompt length (${prompt_tokens.len}) exceeds context size (${s.ctx_size})')
	}

	mut grammar := &engine.Grammar(unsafe { nil })
	if req.grammar != '' {
		grammar = s.model.new_grammar(req.grammar, 'root', engine.GrammarOptions{})!
	} else if req.json_schema != '' {
		gbnf := engine.json_schema_to_grammar(req.json_schema)!
		grammar = s.model.new_grammar(gbnf, 'root', engine.GrammarOptions{})!
	}

	mut slot := s.slots.acquire_best_slot(prompt_tokens, req.cache_prompt)
	s.metrics_mu.lock()
	s.metrics.requests_total++
	s.metrics.requests_processing++
	s.metrics_mu.unlock()

	defer {
		s.slots.release_slot(mut slot)
		s.metrics_mu.lock()
		s.metrics.requests_processing--
		s.metrics_mu.unlock()
	}

	// Shared prefix KV cache reuse.
	prompt_sw := time.new_stopwatch()
	mut tokens_cached := 0
	mut tokens_evaluated := 0
	mut logits := []f32{}
	mut reused_exact := false

	lcp := if req.cache_prompt {
		common_prefix_len(slot.cached_tokens, prompt_tokens)
	} else {
		0
	}

	if req.cache_prompt && lcp > 0 {
		// Exact full prompt match: reuse existing logits when available.
		if lcp == prompt_tokens.len && lcp == slot.cached_tokens.len
			&& slot.ctx.position() == lcp {
			if existing := slot.ctx.logits() {
				logits = existing.clone()
				tokens_cached = lcp
				tokens_evaluated = 0
				reused_exact = true
			}
		}
		if !reused_exact {
			keep := if lcp == prompt_tokens.len { lcp - 1 } else { lcp }
			if keep > 0 {
				if _ := slot.ctx.truncate_prefix(keep) {
					slot.cached_tokens = slot.cached_tokens[..keep].clone()
					suffix := prompt_tokens[keep..]
					logits = slot.ctx.decode(suffix)!
					slot.cached_tokens << suffix
					tokens_cached = keep
					tokens_evaluated = suffix.len
				} else {
					slot.ctx.reset()!
					slot.cached_tokens.clear()
					logits = slot.ctx.decode(prompt_tokens)!
					slot.cached_tokens = prompt_tokens.clone()
					tokens_cached = 0
					tokens_evaluated = prompt_tokens.len
				}
			} else {
				slot.ctx.reset()!
				slot.cached_tokens.clear()
				logits = slot.ctx.decode(prompt_tokens)!
				slot.cached_tokens = prompt_tokens.clone()
				tokens_cached = 0
				tokens_evaluated = prompt_tokens.len
			}
		}
	} else {
		slot.ctx.reset()!
		slot.cached_tokens.clear()
		logits = slot.ctx.decode(prompt_tokens)!
		slot.cached_tokens = prompt_tokens.clone()
		tokens_cached = 0
		tokens_evaluated = prompt_tokens.len
	}
	prompt_ms := f64(prompt_sw.elapsed().nanoseconds()) / 1_000_000.0

	if tokens_cached > 0 {
		s.slots.mu.lock()
		slot.prefix_hits++
		slot.tokens_reused += u64(tokens_cached)
		s.slots.mu.unlock()
	}

	remaining := s.ctx_size - prompt_tokens.len
	max_new := if req.n_predict < 0 {
		remaining
	} else if req.n_predict == 0 {
		0
	} else {
		math.min(req.n_predict, remaining)
	}

	mut sampling := req.sampling
	if sampling.repeat_last_n == -1 {
		sampling.repeat_last_n = s.ctx_size
	}
	mut sampler := engine.new_sampler(sampling)!
	for id in prompt_tokens {
		sampler.accept(id)
	}

	mut matcher := new_stop_matcher(req.stop)
	mut full_content := []string{}
	mut predicted := 0
	mut finish_reason := 'length'
	mut stop_type := 'limit'
	mut stopping_word := ''
	mut single_token := [0]
	pred_sw := time.new_stopwatch()

	for step in 0 .. max_new {
		if !isnil(grammar) {
			grammar.apply(mut logits)!
		}
		id := sampler.sample(logits)!
		if s.model.is_end(id) {
			finish_reason = 'stop'
			stop_type = 'eos'
			break
		}
		if !isnil(grammar) {
			grammar.accept(id)!
		}
		sampler.accept(id)
		predicted++

		piece := s.model.token_piece(id)
		emit, stopped := matcher.push(piece)
		if emit != '' {
			full_content << emit
			if on_piece != unsafe { nil } {
				on_piece(emit)!
			}
		}
		if stopped {
			finish_reason = 'stop'
			stop_type = 'word'
			stopping_word = matcher.word
			// Decode this token if room exists so cache remains consistent up to stop.
			if slot.ctx.position() < s.ctx_size {
				single_token[0] = id
				if _ := slot.ctx.decode(single_token) {
					slot.cached_tokens << id
				}
			}
			break
		}
		// Decode into the KV cache so multi-turn follow-ups reuse generated assistant tokens too.
		if slot.ctx.position() < s.ctx_size {
			single_token[0] = id
			logits = slot.ctx.decode(single_token)!
			slot.cached_tokens << id
		} else if step + 1 < max_new {
			finish_reason = 'length'
			stop_type = 'limit'
			break
		}
	}

	tail := matcher.flush()
	if tail != '' {
		full_content << tail
		if on_piece != unsafe { nil } {
			on_piece(tail)!
		}
	}
	predicted_ms := f64(pred_sw.elapsed().nanoseconds()) / 1_000_000.0

	if max_new == 0 {
		finish_reason = 'stop'
		stop_type = 'limit'
	}

	prompt_per_tok := if tokens_evaluated > 0 { prompt_ms / f64(tokens_evaluated) } else { 0.0 }
	prompt_tps := if prompt_ms > 0 && tokens_evaluated > 0 {
		f64(tokens_evaluated) * 1000.0 / prompt_ms
	} else {
		0.0
	}
	pred_per_tok := if predicted > 0 { predicted_ms / f64(predicted) } else { 0.0 }
	pred_tps := if predicted_ms > 0 && predicted > 0 {
		f64(predicted) * 1000.0 / predicted_ms
	} else {
		0.0
	}

	s.metrics_mu.lock()
	s.metrics.prompt_tokens_total += u64(tokens_evaluated)
	s.metrics.prompt_eval_ms_total += prompt_ms
	s.metrics.predicted_tokens_total += u64(predicted)
	s.metrics.predicted_ms_total += predicted_ms
	if tokens_cached > 0 {
		s.metrics.prefix_cache_hits++
		s.metrics.prefix_tokens_saved += u64(tokens_cached)
	} else {
		s.metrics.prefix_cache_misses++
	}
	s.metrics_mu.unlock()

	return GenerationOutcome{
		content:          full_content.join('')
		finish_reason:    finish_reason
		stop_type:        stop_type
		stopping_word:    stopping_word
		prompt_tokens:    prompt_tokens.len
		tokens_cached:    tokens_cached
		tokens_evaluated: tokens_evaluated
		tokens_predicted: predicted
		timings:          GenerationTimings{
			cache_n:                tokens_cached
			prompt_n:               tokens_evaluated
			prompt_ms:              prompt_ms
			prompt_per_token_ms:    prompt_per_tok
			prompt_per_second:      prompt_tps
			predicted_n:            predicted
			predicted_ms:           predicted_ms
			predicted_per_token_ms: pred_per_tok
			predicted_per_second:   pred_tps
		}
	}
}
