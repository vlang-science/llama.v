module server

import engine
import json2
import math
import net
import net.http
import strings
import sync
import time

// LlamaServer serves OpenAI-compatible and native llama.cpp HTTP/SSE endpoints
// backed by a loaded engine.Model and prefix-caching KV slots.
@[heap]
pub struct LlamaServer {
pub:
	config   ServerConfig
	alias    string
	ctx_size int
	created  i64
mut:
	model      &engine.Model
	slots      &SlotPool
	http_srv   &http.Server = unsafe { nil }
	metrics_mu &sync.Mutex  = sync.new_mutex()
	metrics    ServerMetrics
	req_seq    u64
	bg_thread  thread
	has_bg     bool
	closed     bool
}

// new_server opens the GGUF model described by cfg and initializes the KV slot pool.
pub fn new_server(cfg ServerConfig) !&LlamaServer {
	if cfg.model_path == '' {
		return error('server requires a model path (--model)')
	}
	mut model := engine.open_model(cfg.model_path, cfg.model_options)!
	ctx_limit := model.context_limit()
	mut ctx_size := if cfg.ctx_size > 0 { cfg.ctx_size } else { ctx_limit }
	if ctx_size > ctx_limit {
		model.close() or {}
		return error('--ctx-size (${ctx_size}) exceeds model context (${ctx_limit})')
	}
	max_cache := model.max_cache_positions()
	if max_cache > 0 && i64(ctx_size) > max_cache {
		ctx_size = int(max_cache)
	}
	n_parallel := math.max(1, cfg.n_parallel)
	slots := new_slot_pool(mut model, n_parallel, ctx_size) or {
		model.close() or {}
		return err
	}
	alias := cfg.effective_alias(model.name())
	mut srv := &LlamaServer{
		config:   cfg
		alias:    alias
		ctx_size: ctx_size
		created:  time.now().unix()
		model:    model
		slots:    slots
	}
	if !cfg.no_warmup {
		srv.warmup()
	}
	return srv
}

fn (mut s LlamaServer) warmup() {
	mut slot := s.slots.acquire_best_slot([], false)
	defer {
		s.slots.release_slot(mut slot)
	}
	bos := if s.model.bos_token() >= 0 { s.model.bos_token() } else { 0 }
	if bos >= 0 && bos < s.model.vocab_size() {
		slot.ctx.decode([bos]) or {}
		slot.ctx.reset() or {}
		slot.cached_tokens.clear()
	}
}

// listen_and_serve starts the HTTP server on config.host:config.port and blocks until stopped.
pub fn (mut s LlamaServer) listen_and_serve() ! {
	addr := '${s.config.host}:${s.config.port}'
	listener := net.listen_tcp(.ip, addr)!
	mut http_srv := &http.Server{
		addr:                 addr
		listener:             listener
		handler:              s
		accept_timeout:       500 * time.millisecond
		read_timeout:         300 * time.second
		write_timeout:        300 * time.second
		worker_num:           math.max(4, s.config.n_parallel * 2)
		show_startup_message: false
	}
	s.http_srv = http_srv
	if s.config.show_startup_message {
		eprintln('llama-server: listening on http://${addr} (model=${s.alias}, ctx=${s.ctx_size}, slots=${s.config.n_parallel}, auth=${s.config.has_api_key})')
	}
	http_srv.listen_and_serve()
}

// start_background binds a TCP listener (port 0 chooses an ephemeral port),
// starts serving on a background thread, and returns the bound port number.
pub fn (mut s LlamaServer) start_background() !int {
	addr := '${s.config.host}:${s.config.port}'
	mut listener := net.listen_tcp(.ip, addr)!
	bound := listener.addr()!
	port := bound.port()!
	mut http_srv := &http.Server{
		addr:                    '${s.config.host}:${port}'
		listener:                listener
		handler:                 s
		accept_timeout:          150 * time.millisecond
		read_timeout:            15 * time.second
		write_timeout:           15 * time.second
		max_keep_alive_requests: 1
		worker_num:              math.max(2, s.config.n_parallel * 2)
		show_startup_message:    false
	}
	s.http_srv = http_srv
	s.bg_thread = spawn http_srv.listen_and_serve()
	s.has_bg = true
	http_srv.wait_till_running(max_retries: 200, retry_period_ms: 10)!
	return int(port)
}

// stop shuts down the active HTTP listener without closing the underlying model.
pub fn (mut s LlamaServer) stop() {
	if !isnil(s.http_srv) {
		s.http_srv.stop()
		s.http_srv.shutdown()
		if s.has_bg {
			s.bg_thread.wait()
			s.has_bg = false
		}
		s.http_srv = unsafe { nil }
	}
}

// close stops the HTTP server, releases all KV slots, and closes the GGUF model.
pub fn (mut s LlamaServer) close() ! {
	if s.closed {
		return
	}
	s.closed = true
	s.stop()
	s.slots.close()
	s.model.close()!
}

// handle dispatches incoming HTTP requests to OpenAI and native llama.cpp routes.
pub fn (mut s LlamaServer) handle(req http.Request) http.Response {
	path := request_path(req.url)
	if req.method == .options {
		return cors_preflight_response()
	}
	if req.method == .get && path == '/health' {
		return json_response(200, '{"status":"ok"}')
	}
	// Constant-time Bearer / x-api-key check for all non-health endpoints.
	auth_hdr := req.header.get(.authorization) or { '' }
	x_key_hdr := req.header.get_custom('x-api-key') or { '' }
	if !verify_api_key(s.config.api_key, s.config.has_api_key, auth_hdr, x_key_hdr) {
		return error_response(401, 'Invalid API key', 'authentication_error')
	}
	if req.method == .get {
		match path {
			'/v1/models', '/models' {
				return s.handle_models()
			}
			'/props' {
				return s.handle_props()
			}
			'/slots' {
				if !s.config.enable_slots {
					return error_response(404, 'slots endpoint disabled', 'not_found_error')
				}
				return s.handle_slots()
			}
			'/metrics' {
				if !s.config.enable_metrics {
					return error_response(404, 'metrics endpoint disabled', 'not_found_error')
				}
				return s.handle_metrics()
			}
			else {
				return error_response(404, 'endpoint not found: ${path}', 'not_found_error')
			}
		}
	}
	if req.method == .post {
		match path {
			'/v1/chat/completions', '/chat/completions' {
				return s.handle_chat_completions(req.data)
			}
			'/v1/completions', '/completions' {
				return s.handle_openai_completions(req.data)
			}
			'/completion' {
				return s.handle_native_completion(req.data)
			}
			'/v1/embeddings', '/embeddings', '/embedding' {
				return s.handle_embeddings(req.data)
			}
			'/tokenize' {
				return s.handle_tokenize(req.data)
			}
			'/detokenize' {
				return s.handle_detokenize(req.data)
			}
			else {
				return error_response(404, 'endpoint not found: ${path}', 'not_found_error')
			}
		}
	}
	return error_response(405, 'method not allowed', 'invalid_request_error')
}

fn (mut s LlamaServer) next_id(prefix string) string {
	s.metrics_mu.lock()
	s.req_seq++
	seq := s.req_seq
	s.metrics_mu.unlock()
	return '${prefix}-${s.created}-${seq}'
}

fn (mut s LlamaServer) handle_models() http.Response {
	body := '{"object":"list","data":[{"id":${json2.encode(s.alias)},"object":"model","created":${s.created},"owned_by":"llama.v","meta":{"vocab_size":${s.model.vocab_size()},"n_ctx_train":${s.model.context_limit()},"n_embd":${s.model.embedding_size()},"n_params":${s.model.param_count()},"size":${s.model.file_size_bytes()}}}]}'
	return json_response(200, body)
}

fn (mut s LlamaServer) handle_props() http.Response {
	// Notice: api_key is deliberately omitted and never exposed in /props.
	body := '{"default_generation_settings":{"n_ctx":${s.ctx_size},"n_predict":${s.config.default_n_predict},"temperature":0.0,"top_k":40,"top_p":0.95,"min_p":0.05,"repeat_penalty":1.0,"cache_prompt":true},"total_slots":${s.config.n_parallel},"model_alias":${json2.encode(s.alias)},"model_path":${json2.encode(s.config.model_path)},"chat_template":${json2.encode(s.model.chat_template())},"architecture":${json2.encode(s.model.architecture())},"n_vocab":${s.model.vocab_size()},"n_ctx":${s.ctx_size}}'
	return json_response(200, body)
}

fn (mut s LlamaServer) handle_slots() http.Response {
	statuses := s.slots.statuses()
	return json_response(200, json2.encode(statuses))
}

fn (mut s LlamaServer) handle_metrics() http.Response {
	s.metrics_mu.lock()
	m := s.metrics
	s.metrics_mu.unlock()
	prompt_sec := m.prompt_eval_ms_total / 1000.0
	pred_sec := m.predicted_ms_total / 1000.0
	prompt_tps := if prompt_sec > 0 { f64(m.prompt_tokens_total) / prompt_sec } else { 0.0 }
	pred_tps := if pred_sec > 0 { f64(m.predicted_tokens_total) / pred_sec } else { 0.0 }
	mut b := strings.new_builder(512)
	b.write_string('# HELP llamacpp_requests_total Total number of inference requests.\n')
	b.write_string('# TYPE llamacpp_requests_total counter\n')
	b.write_string('llamacpp_requests_total ${m.requests_total}\n')
	b.write_string('# HELP llamacpp_requests_processing Number of requests currently processing.\n')
	b.write_string('# TYPE llamacpp_requests_processing gauge\n')
	b.write_string('llamacpp_requests_processing ${m.requests_processing}\n')
	b.write_string('# HELP llamacpp_prompt_tokens_total Total prompt tokens evaluated.\n')
	b.write_string('# TYPE llamacpp_prompt_tokens_total counter\n')
	b.write_string('llamacpp_prompt_tokens_total ${m.prompt_tokens_total}\n')
	b.write_string('# HELP llamacpp_prompt_seconds_total Total prompt evaluation time in seconds.\n')
	b.write_string('# TYPE llamacpp_prompt_seconds_total counter\n')
	b.write_string('llamacpp_prompt_seconds_total ${prompt_sec:.6f}\n')
	b.write_string('# HELP llamacpp_prompt_tokens_seconds Average prompt evaluation speed in tokens/s.\n')
	b.write_string('# TYPE llamacpp_prompt_tokens_seconds gauge\n')
	b.write_string('llamacpp_prompt_tokens_seconds ${prompt_tps:.3f}\n')
	b.write_string('# HELP llamacpp_tokens_predicted_total Total generation tokens predicted.\n')
	b.write_string('# TYPE llamacpp_tokens_predicted_total counter\n')
	b.write_string('llamacpp_tokens_predicted_total ${m.predicted_tokens_total}\n')
	b.write_string('# HELP llamacpp_tokens_predicted_seconds_total Total generation time in seconds.\n')
	b.write_string('# TYPE llamacpp_tokens_predicted_seconds_total counter\n')
	b.write_string('llamacpp_tokens_predicted_seconds_total ${pred_sec:.6f}\n')
	b.write_string('# HELP llamacpp_predicted_tokens_seconds Average generation speed in tokens/s.\n')
	b.write_string('# TYPE llamacpp_predicted_tokens_seconds gauge\n')
	b.write_string('llamacpp_predicted_tokens_seconds ${pred_tps:.3f}\n')
	b.write_string('# HELP llamacpp_kv_prefix_cache_hits_total Total shared prefix KV cache hits.\n')
	b.write_string('# TYPE llamacpp_kv_prefix_cache_hits_total counter\n')
	b.write_string('llamacpp_kv_prefix_cache_hits_total ${m.prefix_cache_hits}\n')
	b.write_string('# HELP llamacpp_kv_prefix_cache_tokens_saved_total Total prompt tokens skipped via KV prefix cache.\n')
	b.write_string('# TYPE llamacpp_kv_prefix_cache_tokens_saved_total counter\n')
	b.write_string('llamacpp_kv_prefix_cache_tokens_saved_total ${m.prefix_tokens_saved}\n')
	b.write_string('# HELP llamacpp_embeddings_requests_total Total embedding requests served.\n')
	b.write_string('# TYPE llamacpp_embeddings_requests_total counter\n')
	b.write_string('llamacpp_embeddings_requests_total ${m.embeddings_requests_total}\n')
	mut header := http.new_header_from_map({
		http.CommonHeader.content_type: 'text/plain; version=0.0.4; charset=utf-8'
	})
	add_cors_headers(mut header)
	return http.Response{
		status_code: 200
		status_msg:  'OK'
		header:      header
		body:        b.str()
	}
}

fn (mut s LlamaServer) handle_tokenize(body string) http.Response {
	obj := decode_json_object(body) or {
		return error_response(400, 'invalid JSON: ${err}', 'invalid_request_error')
	}
	content := json_string_field(obj, 'content', '')
	add_special := json_bool_field(obj, 'add_special', true)
	with_pieces := json_bool_field(obj, 'with_pieces', false)
	tokens := s.model.tokenize(content, s.ctx_size, add_bos: add_special, add_eos: false) or {
		return error_response(400, '${err}', 'invalid_request_error')
	}
	if with_pieces {
		mut parts := []string{cap: tokens.len}
		for id in tokens {
			piece := s.model.token_piece(id)
			parts << '{"id":${id},"piece":${json2.encode(piece)}}'
		}
		return json_response(200, '{"tokens":[${parts.join(',')}]}')
	}
	return json_response(200, '{"tokens":${json2.encode(tokens)}}')
}

fn (mut s LlamaServer) handle_detokenize(body string) http.Response {
	obj := decode_json_object(body) or {
		return error_response(400, 'invalid JSON: ${err}', 'invalid_request_error')
	}
	raw_tokens := obj['tokens'] or {
		return error_response(400, 'missing tokens array', 'invalid_request_error')
	}
	arr := raw_tokens as []json2.Any
	mut ids := []int{cap: arr.len}
	for item in arr {
		ids << item.int()
	}
	text := s.model.detokenize(ids)
	return json_response(200, '{"content":${json2.encode(text)}}')
}

fn (mut s LlamaServer) handle_embeddings(body string) http.Response {
	obj := decode_json_object(body) or {
		return error_response(400, 'invalid JSON: ${err}', 'invalid_request_error')
	}
	raw_input := obj['input'] or {
		obj['content'] or {
			return error_response(400, 'missing input field', 'invalid_request_error')
		}
	}
	mut inputs := []string{}
	match raw_input {
		string {
			inputs << raw_input
		}
		[]json2.Any {
			for item in raw_input {
				inputs << item.str()
			}
		}
		else {
			return error_response(400, 'input must be a string or array of strings', 'invalid_request_error')
		}
	}
	if inputs.len == 0 {
		return error_response(400, 'input must not be empty', 'invalid_request_error')
	}
	s.metrics_mu.lock()
	s.metrics.embeddings_requests_total++
	s.metrics_mu.unlock()

	mut data_items := []string{cap: inputs.len}
	mut total_tokens := 0
	for idx, text in inputs {
		tokens := s.model.tokenize(text, s.ctx_size) or {
			return error_response(400, '${err}', 'invalid_request_error')
		}
		total_tokens += tokens.len
		rows := s.model.embed(tokens, s.config.embed_options) or {
			return error_response(500, '${err}', 'server_error')
		}
		vec := if rows.len > 0 { rows[0] } else { []f32{} }
		data_items << '{"object":"embedding","index":${idx},"embedding":${json2.encode(vec)}}'
	}
	resp := '{"object":"list","model":${json2.encode(s.alias)},"data":[${data_items.join(',')}],"usage":{"prompt_tokens":${total_tokens},"total_tokens":${total_tokens}}}'
	return json_response(200, resp)
}

fn (mut s LlamaServer) handle_native_completion(body string) http.Response {
	obj := decode_json_object(body) or {
		return error_response(400, 'invalid JSON: ${err}', 'invalid_request_error')
	}
	prompt := json_string_field(obj, 'prompt', '')
	if prompt == '' {
		return error_response(400, 'prompt must not be empty', 'invalid_request_error')
	}
	stream := json_bool_field(obj, 'stream', false)
	gen_req := s.parse_generation_request(obj, prompt, 'n_predict') or {
		return error_response(400, '${err}', 'invalid_request_error')
	}
	if stream {
		return s.stream_native_completion(gen_req)
	}
	outcome := s.run_generation(gen_req, unsafe { nil }) or {
		s.record_failure()
		return error_response(500, '${err}', 'server_error')
	}
	resp := '{"content":${json2.encode(outcome.content)},"model":${json2.encode(s.alias)},"stop":true,"stop_type":${json2.encode(outcome.stop_type)},"stopping_word":${json2.encode(outcome.stopping_word)},"tokens_predicted":${outcome.tokens_predicted},"tokens_evaluated":${outcome.tokens_evaluated},"tokens_cached":${outcome.tokens_cached},"timings":${json2.encode(outcome.timings)}}'
	return json_response(200, resp)
}

fn (mut s LlamaServer) stream_native_completion(gen_req GenerationRequest) http.Response {
	mut srv := unsafe { s }
	return sse_response(fn [mut srv, gen_req] (mut w http.StreamWriter) ! {
		outcome := srv.run_generation(gen_req, fn [mut w] (piece string) ! {
			chunk := 'data: {"content":${json2.encode(piece)},"stop":false}\n\n'
			w.write_string(chunk)!
		}) or {
			srv.record_failure()
			w.write_string('data: {"error":${json2.encode(err.msg())},"stop":true}\n\n')!
			return
		}
		final_chunk := 'data: {"content":"","stop":true,"stop_type":${json2.encode(outcome.stop_type)},"stopping_word":${json2.encode(outcome.stopping_word)},"tokens_predicted":${outcome.tokens_predicted},"tokens_evaluated":${outcome.tokens_evaluated},"tokens_cached":${outcome.tokens_cached},"timings":${json2.encode(outcome.timings)}}\n\n'
		w.write_string(final_chunk)!
	})
}

fn (mut s LlamaServer) handle_openai_completions(body string) http.Response {
	obj := decode_json_object(body) or {
		return error_response(400, 'invalid JSON: ${err}', 'invalid_request_error')
	}
	prompt := json_string_field(obj, 'prompt', '')
	if prompt == '' {
		return error_response(400, 'prompt must not be empty', 'invalid_request_error')
	}
	stream := json_bool_field(obj, 'stream', false)
	gen_req := s.parse_generation_request(obj, prompt, 'max_tokens') or {
		return error_response(400, '${err}', 'invalid_request_error')
	}
	req_id := s.next_id('cmpl')
	created := time.now().unix()
	if stream {
		return s.stream_openai_completions(gen_req, req_id, created)
	}
	outcome := s.run_generation(gen_req, unsafe { nil }) or {
		s.record_failure()
		return error_response(500, '${err}', 'server_error')
	}
	total_tokens := outcome.prompt_tokens + outcome.tokens_predicted
	resp := '{"id":${json2.encode(req_id)},"object":"text_completion","created":${created},"model":${json2.encode(s.alias)},"choices":[{"text":${json2.encode(outcome.content)},"index":0,"logprobs":null,"finish_reason":${json2.encode(outcome.finish_reason)}}],"usage":{"prompt_tokens":${outcome.prompt_tokens},"completion_tokens":${outcome.tokens_predicted},"total_tokens":${total_tokens}},"timings":${json2.encode(outcome.timings)}}'
	return json_response(200, resp)
}

fn (mut s LlamaServer) stream_openai_completions(gen_req GenerationRequest, req_id string, created i64) http.Response {
	mut srv := unsafe { s }
	model_id := s.alias
	return sse_response(fn [mut srv, gen_req, req_id, created, model_id] (mut w http.StreamWriter) ! {
		outcome := srv.run_generation(gen_req, fn [mut w, req_id, created, model_id] (piece string) ! {
			chunk := 'data: {"id":${json2.encode(req_id)},"object":"text_completion","created":${created},"model":${json2.encode(model_id)},"choices":[{"text":${json2.encode(piece)},"index":0,"logprobs":null,"finish_reason":null}]}\n\n'
			w.write_string(chunk)!
		}) or {
			srv.record_failure()
			w.write_string('data: {"error":{"message":${json2.encode(err.msg())},"type":"server_error"}}\n\n')!
			w.write_string('data: [DONE]\n\n')!
			return
		}
		total_tokens := outcome.prompt_tokens + outcome.tokens_predicted
		final_chunk := 'data: {"id":${json2.encode(req_id)},"object":"text_completion","created":${created},"model":${json2.encode(model_id)},"choices":[{"text":"","index":0,"logprobs":null,"finish_reason":${json2.encode(outcome.finish_reason)}}],"usage":{"prompt_tokens":${outcome.prompt_tokens},"completion_tokens":${outcome.tokens_predicted},"total_tokens":${total_tokens}},"timings":${json2.encode(outcome.timings)}}\n\n'
		w.write_string(final_chunk)!
		w.write_string('data: [DONE]\n\n')!
	})
}

fn (mut s LlamaServer) handle_chat_completions(body string) http.Response {
	obj := decode_json_object(body) or {
		return error_response(400, 'invalid JSON: ${err}', 'invalid_request_error')
	}
	messages := parse_chat_messages(obj) or {
		return error_response(400, '${err}', 'invalid_request_error')
	}
	prompt := format_chat_messages(messages, s.model.chat_template(), s.model.architecture())
	if prompt == '' {
		return error_response(400, 'messages produced an empty prompt', 'invalid_request_error')
	}
	stream := json_bool_field(obj, 'stream', false)
	gen_req := s.parse_generation_request(obj, prompt, 'max_tokens') or {
		return error_response(400, '${err}', 'invalid_request_error')
	}
	req_id := s.next_id('chatcmpl')
	created := time.now().unix()
	if stream {
		return s.stream_chat_completions(gen_req, req_id, created)
	}
	outcome := s.run_generation(gen_req, unsafe { nil }) or {
		s.record_failure()
		return error_response(500, '${err}', 'server_error')
	}
	total_tokens := outcome.prompt_tokens + outcome.tokens_predicted
	resp := '{"id":${json2.encode(req_id)},"object":"chat.completion","created":${created},"model":${json2.encode(s.alias)},"choices":[{"index":0,"message":{"role":"assistant","content":${json2.encode(outcome.content)}},"finish_reason":${json2.encode(outcome.finish_reason)}}],"usage":{"prompt_tokens":${outcome.prompt_tokens},"completion_tokens":${outcome.tokens_predicted},"total_tokens":${total_tokens}},"timings":${json2.encode(outcome.timings)}}'
	return json_response(200, resp)
}

fn (mut s LlamaServer) stream_chat_completions(gen_req GenerationRequest, req_id string, created i64) http.Response {
	mut srv := unsafe { s }
	model_id := s.alias
	return sse_response(fn [mut srv, gen_req, req_id, created, model_id] (mut w http.StreamWriter) ! {
		role_chunk := 'data: {"id":${json2.encode(req_id)},"object":"chat.completion.chunk","created":${created},"model":${json2.encode(model_id)},"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n'
		w.write_string(role_chunk)!
		outcome := srv.run_generation(gen_req, fn [mut w, req_id, created, model_id] (piece string) ! {
			chunk := 'data: {"id":${json2.encode(req_id)},"object":"chat.completion.chunk","created":${created},"model":${json2.encode(model_id)},"choices":[{"index":0,"delta":{"content":${json2.encode(piece)}},"finish_reason":null}]}\n\n'
			w.write_string(chunk)!
		}) or {
			srv.record_failure()
			w.write_string('data: {"error":{"message":${json2.encode(err.msg())},"type":"server_error"}}\n\n')!
			w.write_string('data: [DONE]\n\n')!
			return
		}
		total_tokens := outcome.prompt_tokens + outcome.tokens_predicted
		final_chunk := 'data: {"id":${json2.encode(req_id)},"object":"chat.completion.chunk","created":${created},"model":${json2.encode(model_id)},"choices":[{"index":0,"delta":{},"finish_reason":${json2.encode(outcome.finish_reason)}}],"usage":{"prompt_tokens":${outcome.prompt_tokens},"completion_tokens":${outcome.tokens_predicted},"total_tokens":${total_tokens}},"timings":${json2.encode(outcome.timings)}}\n\n'
		w.write_string(final_chunk)!
		w.write_string('data: [DONE]\n\n')!
	})
}

fn (mut s LlamaServer) record_failure() {
	s.metrics_mu.lock()
	s.metrics.requests_failed++
	s.metrics_mu.unlock()
}

fn (s &LlamaServer) parse_generation_request(obj map[string]json2.Any, prompt string, max_key string) !GenerationRequest {
	mut n_predict := s.config.default_n_predict
	if v := obj['max_completion_tokens'] {
		if v !is json2.Null {
			n_predict = v.int()
		}
	} else if v := obj[max_key] {
		if v !is json2.Null {
			n_predict = v.int()
		}
	} else if v := obj['n_predict'] {
		if v !is json2.Null {
			n_predict = v.int()
		}
	}
	mut sampling := engine.SamplerOptions{}
	if v := obj['temperature'] {
		if v !is json2.Null {
			t := f32(v.f64())
			if t < 0 {
				return error('temperature must be non-negative')
			}
			sampling.temperature = t
		}
	}
	if v := obj['top_p'] {
		if v !is json2.Null {
			sampling.top_p = f32(v.f64())
		}
	}
	if v := obj['top_k'] {
		if v !is json2.Null {
			sampling.top_k = v.int()
		}
	}
	if v := obj['min_p'] {
		if v !is json2.Null {
			sampling.min_p = f32(v.f64())
		}
	}
	if v := obj['repeat_penalty'] {
		if v !is json2.Null {
			sampling.repeat_penalty = f32(v.f64())
		}
	}
	if v := obj['seed'] {
		if v !is json2.Null {
			seed_val := v.i64()
			if seed_val >= 0 {
				sampling.seed = u32(seed_val)
			}
		}
	}
	mut stops := []string{}
	if v := obj['stop'] {
		match v {
			string {
				if v != '' {
					stops << v
				}
			}
			[]json2.Any {
				for item in v {
					text := item.str()
					if text != '' {
						stops << text
					}
				}
			}
			else {}
		}
	}
	mut grammar := json_string_field(obj, 'grammar', '')
	mut schema_json := ''
	if v := obj['json_schema'] {
		if v !is json2.Null {
			schema_json = any_to_json_string(v)
		}
	}
	if rf := obj['response_format'] {
		if rf is map[string]json2.Any {
			rf_type := json_string_field(rf, 'type', '')
			if rf_type == 'json_schema' {
				if js_wrap := rf['json_schema'] {
					if js_wrap is map[string]json2.Any {
						if inner := js_wrap['schema'] {
							schema_json = any_to_json_string(inner)
						}
					}
				} else if inner := rf['schema'] {
					schema_json = any_to_json_string(inner)
				}
			} else if rf_type == 'json_object' && schema_json == '' {
				schema_json = '{"type":"object"}'
			}
		}
	}
	cache_prompt := json_bool_field(obj, 'cache_prompt', true)
	return GenerationRequest{
		prompt:       prompt
		n_predict:    n_predict
		sampling:     sampling
		stop:         stops
		grammar:      grammar
		json_schema:  schema_json
		cache_prompt: cache_prompt
	}
}

fn parse_chat_messages(obj map[string]json2.Any) ![]ChatMessage {
	raw := obj['messages'] or { return error('missing messages array') }
	if raw !is []json2.Any {
		return error('messages must be an array')
	}
	arr := raw as []json2.Any
	if arr.len == 0 {
		return error('messages array must not be empty')
	}
	mut messages := []ChatMessage{cap: arr.len}
	for item in arr {
		if item !is map[string]json2.Any {
			return error('each message must be an object')
		}
		m := item as map[string]json2.Any
		role := json_string_field(m, 'role', 'user')
		mut content := ''
		if raw_content := m['content'] {
			match raw_content {
				string {
					content = raw_content
				}
				[]json2.Any {
					// OpenAI multimodal content array: extract text parts.
					mut parts := []string{}
					for part in raw_content {
						if part is map[string]json2.Any {
							if txt := part['text'] {
								parts << txt.str()
							}
						}
					}
					content = parts.join('')
				}
				else {}
			}
		}
		messages << ChatMessage{
			role:    role
			content: content
		}
	}
	return messages
}

fn decode_json_object(body string) !map[string]json2.Any {
	if body.trim_space() == '' {
		return map[string]json2.Any{}
	}
	parsed := json2.decode[json2.Any](body)!
	if parsed is map[string]json2.Any {
		return parsed
	}
	return error('expected a JSON object')
}

fn json_string_field(obj map[string]json2.Any, key string, fallback string) string {
	if v := obj[key] {
		if v is string {
			return v
		}
	}
	return fallback
}

fn json_bool_field(obj map[string]json2.Any, key string, fallback bool) bool {
	if v := obj[key] {
		if v is bool {
			return v
		}
	}
	return fallback
}

fn any_to_json_string(val json2.Any) string {
	match val {
		string {
			return val
		}
		else {
			return val.str()
		}
	}
}

fn request_path(url string) string {
	if q := url.index('?') {
		return url[..q]
	}
	return url
}

fn add_cors_headers(mut header http.Header) {
	header.add_custom('Access-Control-Allow-Origin', '*') or {}
	header.add_custom('Access-Control-Allow-Headers', 'Content-Type, Authorization, x-api-key') or {}
	header.add_custom('Access-Control-Allow-Methods', 'GET, POST, OPTIONS') or {}
}

fn cors_preflight_response() http.Response {
	mut header := http.new_header()
	add_cors_headers(mut header)
	return http.Response{
		status_code: 204
		status_msg:  'No Content'
		header:      header
	}
}

fn json_response(status int, body string) http.Response {
	mut header := http.new_header_from_map({
		http.CommonHeader.content_type: 'application/json; charset=utf-8'
	})
	add_cors_headers(mut header)
	return http.Response{
		status_code: status
		status_msg:  http.status_from_int(status).str()
		header:      header
		body:        body
	}
}

fn sse_response(stream_fn http.StreamFn) http.Response {
	mut header := http.new_header_from_map({
		http.CommonHeader.content_type:  'text/event-stream; charset=utf-8'
		http.CommonHeader.cache_control: 'no-cache'
	})
	add_cors_headers(mut header)
	return http.Response{
		status_code: 200
		status_msg:  'OK'
		header:      header
		stream:      stream_fn
	}
}

fn error_response(status int, message string, err_type string) http.Response {
	body := '{"error":{"message":${json2.encode(message)},"type":${json2.encode(err_type)},"code":${status}}}'
	return json_response(status, body)
}
