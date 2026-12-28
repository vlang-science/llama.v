module server

import json2
import net.http
import os
import x.secret

fn test_secret_api_key_redaction_and_constant_time_verify() {
	mut cfg := ServerConfig{}
	cfg.set_api_key('sk-super-secret-token-12345')
	assert cfg.has_api_key
	assert cfg.api_key.str() == secret.redacted_marker
	assert !cfg.api_key.str().contains('sk-super-secret')
	assert !json2.encode(cfg.api_key).contains('sk-super-secret')
	assert verify_api_key(cfg.api_key, cfg.has_api_key, 'Bearer sk-super-secret-token-12345', '')
	assert verify_api_key(cfg.api_key, cfg.has_api_key, 'bearer sk-super-secret-token-12345', '')
	assert verify_api_key(cfg.api_key, cfg.has_api_key, '', 'sk-super-secret-token-12345')
	assert !verify_api_key(cfg.api_key, cfg.has_api_key, 'Bearer wrong-token', '')
	assert !verify_api_key(cfg.api_key, cfg.has_api_key, '', '')
	assert verify_api_key(secret.new(''), false, '', '')
}

fn test_chat_template_formatting_and_prefix_stability() {
	turn1 := [
		ChatMessage{ role: 'system', content: 'You are helpful.' },
		ChatMessage{ role: 'user', content: 'Hello' },
	]
	turn2 := [
		ChatMessage{ role: 'system', content: 'You are helpful.' },
		ChatMessage{ role: 'user', content: 'Hello' },
		ChatMessage{ role: 'assistant', content: 'Hi there!' },
		ChatMessage{ role: 'user', content: 'How are you?' },
	]
	p1_chatml := format_chat_messages(turn1, '<|im_start|>', 'qwen3')
	p2_chatml := format_chat_messages(turn2, '<|im_start|>', 'qwen3')
	assert p2_chatml.starts_with(p1_chatml)

	p1_plain := format_chat_messages(turn1, '', 'llama')
	p2_plain := format_chat_messages(turn2, '', 'llama')
	assert p2_plain.starts_with(p1_plain)
}

fn test_llama_server_all_endpoints_auth_sse_and_prefix_cache() ! {
	model_path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	api_secret := 'test-llama-v-secret-key-9876'
	mut cfg := ServerConfig{
		host:                 '127.0.0.1'
		port:                 0
		model_path:           model_path
		alias:                'stories-260k'
		ctx_size:             512
		n_parallel:           1
		enable_metrics:       true
		enable_slots:         true
		default_n_predict:    16
		show_startup_message: false
	}
	cfg.set_api_key(api_secret)

	mut srv := new_server(cfg)!
	port := srv.start_background()!
	defer {
		srv.close() or { panic(err) }
	}
	base := 'http://127.0.0.1:${port}'

	// 1. GET /health succeeds without authentication.
	health := http.get('${base}/health')!
	assert health.status_code == 200
	assert health.body == '{"status":"ok"}'

	// 2. Auth rejection without key and with wrong key.
	unauth := http.get('${base}/v1/models')!
	assert unauth.status_code == 401
	wrong_hdr := http.new_header(key: .authorization, value: 'Bearer wrong-key')
	wrong := http.fetch(url: '${base}/v1/models', method: .get, header: wrong_hdr)!
	assert wrong.status_code == 401

	// Authorized headers for all subsequent requests.
	mut auth_hdr := http.new_header(key: .authorization, value: 'Bearer ${api_secret}')
	auth_hdr.set(.content_type, 'application/json')

	// 3. GET /v1/models
	models_resp := http.fetch(url: '${base}/v1/models', method: .get, header: auth_hdr)!
	assert models_resp.status_code == 200
	assert models_resp.body.contains('"stories-260k"')
	assert models_resp.body.contains('"object":"list"')

	// 4. GET /props never leaks API key.
	props_resp := http.fetch(url: '${base}/props', method: .get, header: auth_hdr)!
	assert props_resp.status_code == 200
	assert props_resp.body.contains('"total_slots":1')
	assert props_resp.body.contains('"model_alias":"stories-260k"')
	assert !props_resp.body.contains(api_secret)

	// 5. POST /tokenize and POST /detokenize
	tok_resp := http.fetch(
		url:    '${base}/tokenize'
		method: .post
		header: auth_hdr
		data:   '{"content":"Once upon a time","add_special":true}'
	)!
	assert tok_resp.status_code == 200
	tok_obj := decode_json_object(tok_resp.body)!
	tok_arr := (tok_obj['tokens'] or { panic('missing tokens') }) as []json2.Any
	assert tok_arr.len >= 4

	detok_resp := http.fetch(
		url:    '${base}/detokenize'
		method: .post
		header: auth_hdr
		data:   '{"tokens":${json2.encode(tok_arr.map(it.int()))}}'
	)!
	assert detok_resp.status_code == 200
	assert detok_resp.body.contains('Once upon a time')

	// 6. POST /v1/embeddings (single string & batch array)
	emb_single := http.fetch(
		url:    '${base}/v1/embeddings'
		method: .post
		header: auth_hdr
		data:   '{"model":"stories-260k","input":"Once upon a time"}'
	)!
	assert emb_single.status_code == 200
	emb_obj := decode_json_object(emb_single.body)!
	emb_data := (emb_obj['data'] or { panic('missing embedding data') }) as []json2.Any
	assert emb_data.len == 1

	emb_batch := http.fetch(
		url:    '${base}/v1/embeddings'
		method: .post
		header: auth_hdr
		data:   '{"model":"stories-260k","input":["Once upon a time","A little girl"]}'
	)!
	assert emb_batch.status_code == 200
	emb_batch_obj := decode_json_object(emb_batch.body)!
	emb_batch_data := (emb_batch_obj['data'] or { panic('missing batch data') }) as []json2.Any
	assert emb_batch_data.len == 2

	// 7. POST /completion (non-streaming)
	comp_resp := http.fetch(
		url:    '${base}/completion'
		method: .post
		header: auth_hdr
		data:   '{"prompt":"Once upon a time","n_predict":8,"temperature":0}'
	)!
	assert comp_resp.status_code == 200
	assert comp_resp.body.contains(', there was a little girl')
	assert comp_resp.body.contains('"timings"')

	// 8. POST /completion (streaming SSE)
	comp_sse := http.fetch(
		url:    '${base}/completion'
		method: .post
		header: auth_hdr
		data:   '{"prompt":"Once upon a time","n_predict":6,"temperature":0,"stream":true}'
	)!
	assert comp_sse.status_code == 200
	assert comp_sse.body.contains('data: {')
	assert comp_sse.body.contains('"stop":true')

	// 9. POST /v1/completions (non-streaming and streaming SSE)
	oai_comp := http.fetch(
		url:    '${base}/v1/completions'
		method: .post
		header: auth_hdr
		data:   '{"model":"stories-260k","prompt":"Once upon a time","max_tokens":8,"temperature":0}'
	)!
	assert oai_comp.status_code == 200
	assert oai_comp.body.contains('"object":"text_completion"')
	assert oai_comp.body.contains(', there was a little girl')

	oai_comp_sse := http.fetch(
		url:    '${base}/v1/completions'
		method: .post
		header: auth_hdr
		data:   '{"model":"stories-260k","prompt":"Once upon a time","max_tokens":6,"temperature":0,"stream":true}'
	)!
	assert oai_comp_sse.status_code == 200
	assert oai_comp_sse.body.contains('data: [DONE]')

	// 10. POST /v1/chat/completions with response_format JSON Schema -> GBNF grammar
	chat_schema := http.fetch(
		url:    '${base}/v1/chat/completions'
		method: .post
		header: auth_hdr
		data:   '{"model":"stories-260k","messages":[{"role":"user","content":"Output: "}],"max_tokens":16,"temperature":0,"response_format":{"type":"json_schema","json_schema":{"name":"ok","schema":{"type":"object","properties":{"ok":{"const":true}},"required":["ok"]}}}}'
	)!
	assert chat_schema.status_code == 200
	schema_obj := decode_json_object(chat_schema.body)!
	choices := (schema_obj['choices'] or { panic('missing choices') }) as []json2.Any
	first_choice := choices[0] as map[string]json2.Any
	msg := (first_choice['message'] or { panic('missing message') }) as map[string]json2.Any
	content := (msg['content'] or { panic('missing content') }).str()
	parsed_content := decode_json_object(content)!
	assert (parsed_content['ok'] or { json2.Any(false) }).bool() == true

	// 10b. Stop sequence trims stopping word cleanly.
	stop_resp := http.fetch(
		url:    '${base}/completion'
		method: .post
		header: auth_hdr
		data:   '{"prompt":"Once upon a time","n_predict":16,"temperature":0,"stop":["little"]}'
	)!
	assert stop_resp.status_code == 200
	stop_obj := decode_json_object(stop_resp.body)!
	assert (stop_obj['stop_type'] or { json2.Any('') }).str() == 'word'
	assert (stop_obj['stopping_word'] or { json2.Any('') }).str() == 'little'
	assert !(stop_obj['content'] or { json2.Any('') }).str().contains('little')

	// 11. POST /v1/chat/completions streaming SSE
	chat_sse := http.fetch(
		url:    '${base}/v1/chat/completions'
		method: .post
		header: auth_hdr
		data:   '{"model":"stories-260k","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":6,"temperature":0,"stream":true}'
	)!
	assert chat_sse.status_code == 200
	assert chat_sse.body.contains('"object":"chat.completion.chunk"')
	assert chat_sse.body.contains('"role":"assistant"')
	assert chat_sse.body.contains('data: [DONE]')

	// 12. Multi-turn Shared Prefix KV Cache Hit Verification
	long_system := 'Once upon a time, there was a little girl named Lily who lived in a big green forest with her dog Max and her cat Bella. Every morning she walked along the sunny path by the sparkling river to pick sweet berries and talk to the friendly birds in the tall oak trees. '
	turn1_body := '{"model":"stories-260k","messages":[{"role":"system","content":${json2.encode(long_system)}},{"role":"user","content":"Tell me what happened first."}],"max_tokens":4,"temperature":0,"cache_prompt":true}'
	turn1_resp := http.fetch(
		url:    '${base}/v1/chat/completions'
		method: .post
		header: auth_hdr
		data:   turn1_body
	)!
	assert turn1_resp.status_code == 200, turn1_resp.body
	t1_obj := decode_json_object(turn1_resp.body)!
	t1_timings := (t1_obj['timings'] or { panic('missing t1 timings') }) as map[string]json2.Any
	t1_prompt_n := (t1_timings['prompt_n'] or { json2.Any(0) }).int()
	assert t1_prompt_n >= 80, 'expected >= 80 prompt tokens, got ${t1_prompt_n}'

	// Turn 2 shares the entire long system prompt + first user turn, only adding a short suffix.
	turn2_body := '{"model":"stories-260k","messages":[{"role":"system","content":${json2.encode(long_system)}},{"role":"user","content":"Tell me what happened first."},{"role":"assistant","content":"She smiled."},{"role":"user","content":"Next?"}],"max_tokens":4,"temperature":0,"cache_prompt":true}'
	turn2_resp := http.fetch(
		url:    '${base}/v1/chat/completions'
		method: .post
		header: auth_hdr
		data:   turn2_body
	)!
	assert turn2_resp.status_code == 200, turn2_resp.body
	t2_obj := decode_json_object(turn2_resp.body)!
	t2_timings := (t2_obj['timings'] or { panic('missing t2 timings') }) as map[string]json2.Any
	t2_cache_n := (t2_timings['cache_n'] or { json2.Any(0) }).int()
	t2_prompt_n := (t2_timings['prompt_n'] or { json2.Any(0) }).int()
	assert t2_cache_n >= 80, 'expected shared prefix cache hit >= 80 tokens, got ${t2_cache_n}'
	assert t2_prompt_n < t1_prompt_n, 'expected fewer evaluated tokens on turn 2 (${t2_prompt_n} vs ${t1_prompt_n})'

	// 13. GET /slots and GET /metrics
	slots_resp := http.fetch(url: '${base}/slots', method: .get, header: auth_hdr)!
	assert slots_resp.status_code == 200
	assert slots_resp.body.contains('"prefix_hits":')
	assert slots_resp.body.contains('"tokens_reused":')

	metrics_resp := http.fetch(url: '${base}/metrics', method: .get, header: auth_hdr)!
	assert metrics_resp.status_code == 200
	assert metrics_resp.body.contains('llamacpp_requests_total')
	assert metrics_resp.body.contains('llamacpp_kv_prefix_cache_hits_total')
	assert metrics_resp.body.contains('llamacpp_kv_prefix_cache_tokens_saved_total')
}
