module main

import engine
import json2
import x.secret

fn test_argv0_and_subcommand_dispatch() {
	mut mode, mut rest := detect_cli_mode('/usr/local/bin/llama-server', ['-m', 'a.gguf', '--port',
		'8081'])
	assert mode == .server
	assert rest == ['-m', 'a.gguf', '--port', '8081']

	mode, rest = detect_cli_mode('C:\\bin\\llama-bench.exe', ['-m', 'a.gguf', '-p', '64'])
	assert mode == .bench
	assert rest == ['-m', 'a.gguf', '-p', '64']

	mode, rest = detect_cli_mode('llama-embedding', ['-m', 'a.gguf', '-p', 'hello'])
	assert mode == .embedding
	assert rest == ['-m', 'a.gguf', '-p', 'hello']

	mode, rest = detect_cli_mode('llama-tokenize', ['-m', 'a.gguf', '-p', 'hello'])
	assert mode == .tokenize
	assert rest == ['-m', 'a.gguf', '-p', 'hello']

	mode, rest = detect_cli_mode('llama-cli', ['-m', 'a.gguf', '-p', 'hi'])
	assert mode == .cli
	assert rest == ['-m', 'a.gguf', '-p', 'hi']

	mode, rest = detect_cli_mode('llama-v', ['server', '-m', 'a.gguf'])
	assert mode == .server
	assert rest == ['-m', 'a.gguf']

	mode, rest = detect_cli_mode('llama-v', ['bench', '-m', 'a.gguf'])
	assert mode == .bench
	assert rest == ['-m', 'a.gguf']

	mode, rest = detect_cli_mode('llama-v', ['embedding', '-m', 'a.gguf'])
	assert mode == .embedding
	assert rest == ['-m', 'a.gguf']

	mode, rest = detect_cli_mode('llama-v', ['tokenize', '-m', 'a.gguf'])
	assert mode == .tokenize
	assert rest == ['-m', 'a.gguf']

	mode, rest = detect_cli_mode('llama-v', ['-m', 'a.gguf', '--server', '--port', '9000'])
	assert mode == .server
	assert rest == ['-m', 'a.gguf', '--port', '9000']
}

fn test_cli_llama_cpp_flag_aliases() ! {
	opts := parse_options([
		'-m',
		'model.gguf',
		'-p',
		'Once upon a time',
		'-n',
		'-1',
		'-c',
		'256',
		'-t',
		'4',
		'-ngl',
		'0',
		'--temp',
		'0.7',
		'--top-k',
		'40',
		'--top-p',
		'0.9',
		'--min-p',
		'0.05',
		'--repeat-penalty',
		'1.1',
		'--seed',
		'-1',
		'--no-display-prompt',
		'--single-turn',
		'--simple-io',
		'--no-warmup',
		'--no-mmap',
		'--mlock',
		'-fa',
		'on',
		'--alias',
		'my-model',
		'--embeddings',
	])!
	assert opts.model == 'model.gguf'
	assert opts.prompt == 'Once upon a time'
	assert (opts.predict or { 0 }) == automatic_tokens
	assert opts.context == 256
	assert opts.engine.threads == 4
	assert opts.engine.backend == .cpu
	assert (opts.engine.n_gpu_layers or { -1 }) == 0
	assert opts.no_display_prompt
	assert opts.no_warmup
	assert opts.engine.no_mmap
	assert opts.engine.mlock
	assert opts.alias == 'my-model'
	assert opts.embedding
	assert opts.sampling.seed == none

	gpu_opts := parse_options(['-m', 'model.gguf', '-ngl', '12', '--flash-attn'])!
	assert gpu_opts.engine.backend == .gpu
	assert (gpu_opts.engine.n_gpu_layers or { 0 }) == 12
}

fn test_server_options_parsing_and_secret_redaction() ! {
	cfg, help := parse_server_options([
		'-m',
		'models/stories260K.gguf',
		'--alias',
		'stories',
		'--host',
		'0.0.0.0',
		'--port',
		'8090',
		'-c',
		'512',
		'-t',
		'2',
		'-np',
		'4',
		'-ngl',
		'0',
		'--api-key',
		'sk-secret-key-xyz',
		'--metrics',
		'--slots',
		'--embeddings',
		'-fa',
		'auto',
		'--no-warmup',
	])!
	assert !help
	assert cfg.model_path == 'models/stories260K.gguf'
	assert cfg.alias == 'stories'
	assert cfg.host == '0.0.0.0'
	assert cfg.port == 8090
	assert cfg.ctx_size == 512
	assert cfg.model_options.threads == 2
	assert cfg.n_parallel == 4
	assert cfg.model_options.backend == engine.Backend.cpu
	assert cfg.has_api_key
	assert cfg.api_key.str() == secret.redacted_marker
	assert !json2.encode(cfg.api_key).contains('sk-secret-key-xyz')
	assert cfg.enable_metrics
	assert cfg.enable_slots
	assert cfg.embedding
	assert cfg.no_warmup
}
