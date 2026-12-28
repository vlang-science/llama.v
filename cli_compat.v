module main

import engine
import json2
import os
import server
import strconv

// CliMode selects the active llama.cpp-compatible dispatch entrypoint.
enum CliMode {
	cli
	server
	bench
	embedding
	tokenize
}

const server_usage = 'Usage: llama-server -m MODEL.gguf [options]
   or: llama-v server -m MODEL.gguf [options]

  -m, --model PATH          GGUF model path or first shard
  -a, --alias NAME          Advertised model ID for /v1/models and /props
      --host ADDR           Bind address (default: 127.0.0.1)
      --port PORT           Listen port (default: 8080)
  -c, --ctx-size N          Context size per slot (default: model maximum)
  -t, --threads N           CPU worker threads (default: auto)
 -np, --parallel N          Number of concurrent KV cache slots (default: 1)
  -n, --n-predict N         Default max predicted tokens (default: 128)
      --api-key KEY         Require Bearer / x-api-key authentication (redacted via x.secret)
      --metrics             Enable Prometheus /metrics endpoint (default: on)
      --no-metrics          Disable /metrics endpoint
      --slots               Enable /slots endpoint (default: on)
      --no-slots            Disable /slots endpoint
      --embedding, --embeddings  Enable embedding options
      --pooling MODE        Embedding pooling: none, mean, cls, or last
      --embd-normalize N    Embedding normalization p-norm (default: 2)
      --backend NAME        Backend: cpu, vulkan, cuda, metal, or opencl
      --gpu                 Select first compiled GPU backend
 -ngl, --n-gpu-layers N     GPU offload layer count (0 = CPU, >0 or auto = GPU)
      --gpu-experts IDS     MoE GPU expert placement
      --gpu-attention       Run causal attention with persistent GPU KV cache
      --gpu-kv-type TYPE    GPU KV cache storage type (f32, f16, q8_0)
      --cpu-moe             Keep routed expert weights on CPU
  -fa, --flash-attn [MODE]  Accepted for llama.cpp compatibility (on/off/auto)
      --no-mmap             Read model files into RAM instead of memory-mapping
      --mlock               Lock model pages in RAM (best-effort)
      --no-warmup           Skip startup warmup decode
  -h, --help                Show server usage'

const tokenize_usage = 'Usage: llama-tokenize -m MODEL.gguf -p TEXT [options]
   or: llama-v tokenize -m MODEL.gguf -p TEXT [options]

  -m, --model PATH          GGUF model path
  -p, --prompt TEXT         Text to tokenize
      --ids                 Print JSON array of token IDs only
      --no-bos              Do not prepend the BOS token
  -h, --help                Show tokenize usage'

// detect_cli_mode determines the active mode from argv[0] basename (supporting
// symlinks like llama-server, llama-cli, llama-bench, llama-embedding,
// llama-tokenize) or from an explicit subcommand / --server flag.
fn detect_cli_mode(argv0 string, args []string) (CliMode, []string) {
	mut base := os.base(argv0).to_lower()
	if base.ends_with('.exe') {
		base = base[..base.len - 4]
	}
	match base {
		'llama-server' { return .server, args }
		'llama-bench' { return .bench, args }
		'llama-embedding' { return .embedding, args }
		'llama-tokenize' { return .tokenize, args }
		'llama-cli' { return .cli, args }
		else {}
	}
	if args.len > 0 && !args[0].starts_with('-') {
		match args[0] {
			'server', 'llama-server' { return .server, args[1..] }
			'bench', 'llama-bench' { return .bench, args[1..] }
			'embedding', 'llama-embedding' { return .embedding, args[1..] }
			'tokenize', 'llama-tokenize' { return .tokenize, args[1..] }
			'cli', 'llama-cli' { return .cli, args[1..] }
			else {}
		}
	}
	for idx, arg in args {
		if arg == '--server' {
			mut rest := []string{cap: args.len - 1}
			for j, a in args {
				if j != idx {
					rest << a
				}
			}
			return .server, rest
		}
	}
	return .cli, args
}

fn is_flash_attn_value(v string) bool {
	return v in ['on', 'off', 'auto', '1', '0', 'true', 'false']
}

fn parse_server_options(args []string) !(server.ServerConfig, bool) {
	mut cfg := server.ServerConfig{}
	mut explicit_cpu := false
	for i := 0; i < args.len; i++ {
		arg := args[i]
		match arg {
			'-h', '--help' {
				return cfg, true
			}
			'--gpu' {
				explicit_cpu = false
				cfg.model_options.backend = .gpu
			}
			'--cpu-moe' {
				cfg.model_options.cpu_moe = true
			}
			'--gpu-attention' {
				cfg.model_options.gpu_attention = true
			}
			'--metrics' {
				cfg.enable_metrics = true
			}
			'--no-metrics' {
				cfg.enable_metrics = false
			}
			'--slots' {
				cfg.enable_slots = true
			}
			'--no-slots' {
				cfg.enable_slots = false
			}
			'--embedding', '--embeddings' {
				cfg.embedding = true
			}
			'--no-warmup' {
				cfg.no_warmup = true
			}
			'--no-mmap' {
				cfg.model_options.no_mmap = true
			}
			'--mlock' {
				cfg.model_options.mlock = true
			}
			'--simple-io', '--single-turn', '-st', '--no-display-prompt' {}
			'-fa', '--flash-attn' {
				if i + 1 < args.len && is_flash_attn_value(args[i + 1]) {
					i++
				}
			}
			'-m', '--model', '-a', '--alias', '--host', '--port', '-c', '--ctx-size', '-t',
			'--threads', '-np', '--parallel', '-n', '--n-predict', '--api-key', '--pooling',
			'--embd-normalize', '--backend', '-ngl', '--n-gpu-layers', '--gpu-experts',
			'--gpu-kv-type', '--model-budget-mib', '--host-weight-budget-mib', '--gpu-budget-mib',
			'--cache-budget-mib' {
				i++
				if i >= args.len {
					return error('${arg} requires a value')
				}
				value := args[i]
				match arg {
					'-m', '--model' {
						cfg.model_path = value
					}
					'-a', '--alias' {
						cfg.alias = value
					}
					'--host' {
						cfg.host = value
					}
					'--port' {
						port := int(strconv.parse_uint(value, 10, 16)!)
						cfg.port = port
					}
					'-c', '--ctx-size' {
						ctx := int(strconv.parse_uint(value, 10, 31)!)
						if ctx == 0 {
							return error('${arg} must be positive')
						}
						cfg.ctx_size = ctx
					}
					'-t', '--threads' {
						t := int(strconv.parse_uint(value, 10, 31)!)
						if t == 0 {
							return error('${arg} must be positive')
						}
						cfg.model_options.threads = t
					}
					'-np', '--parallel' {
						np := int(strconv.parse_uint(value, 10, 31)!)
						if np == 0 {
							return error('${arg} must be positive')
						}
						cfg.n_parallel = np
					}
					'-n', '--n-predict' {
						cfg.default_n_predict = if value == 'auto' || value == '-1' {
							-1
						} else {
							int(strconv.parse_uint(value, 10, 31)!)
						}
					}
					'--api-key' {
						cfg.set_api_key(value)
					}
					'--pooling' {
						cfg.embed_options.pooling = engine.parse_embedding_pooling(value)!
					}
					'--embd-normalize' {
						norm := int(strconv.parse_int(value, 10, 32)!)
						if norm < -1 {
							return error('--embd-normalize must be -1 or greater')
						}
						cfg.embed_options.normalization = norm
					}
					'--backend' {
						cfg.model_options.backend = engine.parse_backend(value)!
						explicit_cpu = cfg.model_options.backend == .cpu
					}
					'-ngl', '--n-gpu-layers' {
						cfg.model_options.n_gpu_layers = parse_gpu_layers(value)!
					}
					'--gpu-kv-type' {
						cfg.model_options.gpu_kv_type = engine.parse_gpu_kv_type(value)!
					}
					'--gpu-experts' {
						if value == 'dynamic' {
							cfg.model_options.dynamic_experts = true
						} else {
							cfg.model_options.gpu_experts = parse_gpu_experts(value)!
						}
					}
					'--model-budget-mib' {
						cfg.model_options.max_model_bytes = budget_bytes(arg, value)!
					}
					'--host-weight-budget-mib' {
						cfg.model_options.max_decoded_weight_bytes = budget_bytes(arg, value)!
					}
					'--gpu-budget-mib' {
						cfg.model_options.max_gpu_weight_bytes = budget_bytes(arg, value)!
					}
					'--cache-budget-mib' {
						cfg.model_options.max_cache_bytes = budget_bytes(arg, value)!
					}
					else {}
				}
			}
			else {
				return error('unknown server argument ${arg}')
			}
		}
	}
	if cfg.model_path == '' {
		return error('specify a model with --model')
	}
	if layers := cfg.model_options.n_gpu_layers {
		if layers == 0 {
			cfg.model_options.backend = .cpu
		} else if explicit_cpu {
			return error('--backend cpu requires --n-gpu-layers 0')
		} else if cfg.model_options.backend == .cpu {
			cfg.model_options.backend = .gpu
		}
	}
	return cfg, false
}

fn run_server_cli(args []string) ! {
	cfg, help := parse_server_options(args)!
	if help {
		println(server_usage)
		return
	}
	mut srv := server.new_server(cfg)!
	defer {
		srv.close() or { eprintln('llama-server: ${err}') }
	}
	srv.listen_and_serve()!
}

fn run_tokenize_cli(args []string) ! {
	mut model_path := ''
	mut prompt := ''
	mut ids_only := false
	mut add_bos := true
	for i := 0; i < args.len; i++ {
		arg := args[i]
		match arg {
			'-h', '--help' {
				println(tokenize_usage)
				return
			}
			'--ids' {
				ids_only = true
			}
			'--no-bos' {
				add_bos = false
			}
			'-m', '--model', '-p', '--prompt' {
				i++
				if i >= args.len {
					return error('${arg} requires a value')
				}
				if arg in ['-m', '--model'] {
					model_path = args[i]
				} else {
					prompt = args[i]
				}
			}
			else {
				return error('unknown tokenize argument ${arg}')
			}
		}
	}
	if model_path == '' {
		return error('specify a model with --model')
	}
	mut model := engine.open_model(model_path)!
	defer {
		model.close() or { eprintln('llama-tokenize: ${err}') }
	}
	tokens := model.tokenize(prompt, model.context_limit(), add_bos: add_bos, add_eos: false)!
	if ids_only {
		println(json2.encode(tokens))
		return
	}
	for id in tokens {
		piece := model.token_piece(id)
		println('${id:6} -> ${json2.encode(piece)}')
	}
}
