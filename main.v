module main

import engine
import json2
import math
import os
import strconv

const usage = 'Usage: llama-v [cli|server|bench|embedding|tokenize] -m MODEL.gguf [options]
   or: llama-cli / llama-server / llama-bench / llama-embedding / llama-tokenize [options]

  -m, --model PATH       Little-endian GGUF v2/v3 model or its first shard
  -p, --prompt TEXT      Text to continue (default: empty)
      --mmproj PATH      Vision and/or audio projector GGUF
      --image PATH       Load an image for a <__media__> prompt marker (repeatable)
      --audio PATH       Load a WAV, FLAC, or MPEG audio clip for a <__media__> marker (repeatable)
      --audio-stream     Project audio files in streaming batches (Gemma 4 and EmbeddingGemma 2)
      --video PATH       Load sampled video frames for a <__media__> marker (repeatable)
      --video-fps FPS    Sample video at this rate (default: 4, non-positive: source rate)
      --video-timestamp-interval-ms N  Timestamp interval (default: 5000, non-positive: disabled)
      --video-ffmpeg-bin-dir DIR       Find ffmpeg and ffprobe in this directory
  -n, --n-predict N|auto|-1 Maximum new tokens (default: 32), or generate to EOS
  -c, --ctx-size N       Context size in tokens (default: model maximum)
  -t, --threads N        CPU worker threads (default: auto)
      --auto            Same as -n auto, bounded by context and cache size
      --no-display-prompt Omit the input prompt from stdout
      --single-turn, --simple-io, --no-warmup, -fa/--flash-attn  llama.cpp CLI aliases
      --server          Start the OpenAI and native llama.cpp HTTP/SSE server
      --thinking        Start a Qwen3-family thinking turn from a question
      --until-answer    Bound Qwen3-family thinking and continue the answer (default: auto)
      --temp T          Sampling temperature (default: 0, greedy)
      --seed N          Sampling seed (default: random, -1 for random)
      --embedding, --embeddings Return embeddings as a JSON array
      --pooling MODE    Use none, mean, cls, or last (default: model setting)
      --embd-normalize N Use -1 for raw values, 0 for max scaling, or a positive p-norm (default: 2)
' + sampler_usage + '
      --grammar GBNF    Constrain generated tokens with a GBNF grammar
      --grammar-file PATH Read the grammar from a file
  -j, --json-schema JSON Constrain generation with a JSON Schema
 -jf, --json-schema-file PATH Read the JSON Schema from a file
      --grammar-root RULE Start rule (default: root)
      --grammar-trigger-token ID   Apply the grammar from this token
      --grammar-trigger-word TEXT  Apply the grammar from this literal text
      --backend NAME    Use cpu (default), vulkan, cuda, metal, or opencl for matrix-vector products
      --gpu             Use the first compiled GPU backend in the order Vulkan, CUDA, Metal, OpenCL
 -ngl, --n-gpu-layers N Offload projections in the last N blocks (0 = CPU, auto = fit device memory)
      --gpu-experts IDS  MoE placement per GPU layer (auto, dynamic, or IDs such as 0,3,7)
      --gpu-attention    Run causal attention with a persistent GPU KV cache
      --host-kv-type TYPE Host KV storage (f32, f16 or q8_0, default f32)
      --gpu-kv-type TYPE GPU KV with --gpu-attention (defaults to --host-kv-type)
      --cpu-moe         Keep routed expert weights on CPU with --n-gpu-layers
      --model-draft PATH       Draft GGUF for speculative decoding
      --spec-type MODE         draft-simple, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache, or none
      --spec-draft-n-max N     Maximum draft tokens per verification (default: 3)
      --spec-draft-n-min N     Minimum draft tokens to verify (default: 0)
      --spec-draft-p-min P     Minimum top-10 draft probability (default: 0)
      --spec-draft-sampling MODE   greedy or probabilistic (default: greedy)
      --spec-ngram-simple-size-n N Lookup suffix length (default: 12)
      --spec-ngram-simple-size-m N Maximum continuation length (default: 48)
      --spec-ngram-map-k-size-n N  Indexed suffix length (default: 12)
      --spec-ngram-map-k-size-m N  Indexed continuation length (default: 48)
      --spec-ngram-map-k-min-hits N Key-only compatibility setting (default: 1)
      --spec-ngram-map-k4v-size-n N    Indexed suffix length (default: 12)
      --spec-ngram-map-k4v-size-m N    Indexed continuation length (default: 48)
      --spec-ngram-map-k4v-min-hits N  Minimum key hits before drafting (default: 1)
      --spec-ngram-mod-n-match N  Lookup suffix length (default: 24)
      --spec-ngram-mod-n-max N    Maximum continuation length (default: 64)
      --spec-ngram-mod-n-min N    Minimum continuation length on a miss (default: 48)
      --lookup-cache-static PATH  Read a fixed corpus cache for ngram-cache
      --lookup-cache-dynamic PATH Read and update a generation cache for ngram-cache
      --lora PATH       Apply a LoRA adapter at scale 1
      --lora-scaled PATH:SCALE Apply an adapter at the given scale
      --control-vector PATH Apply a GGUF control vector at scale 1
      --control-vector-scaled PATH:SCALE Apply a control vector at the given scale
      --control-vector-layer-range START END Set the inclusive block range
      --model-budget-mib N       Total mapped GGUF size (default: 12288)
      --host-weight-budget-mib N Decoded host weights (default: 768)
      --gpu-budget-mib N         GPU weights (default: 12288)
      --cache-budget-mib N       Attention and recurrent cache per context (default: 128)
      --no-mmap         Read model files into RAM instead of memory-mapping
      --mlock           Lock model pages in RAM (best-effort)
  -h, --help            Show usage'

const automatic_tokens = -1

struct AdapterFile {
	path  string
	scale f32 = 1
}

struct Options {
mut:
	model             string
	prompt            string
	alias             string
	mmproj            string
	media             []MediaFile
	video_options     CliVideoOptions
	audio_stream      bool
	predict           ?int
	context           int
	sampling          engine.SamplerOptions
	engine            engine.ModelOptions
	help              bool
	thinking          bool
	until_answer      bool
	no_display_prompt bool
	no_warmup         bool
	grammar           ?string
	grammar_file      ?string
	schema            ?string
	schema_file       ?string
	grammar_root      string = 'root'
	triggers          engine.GrammarOptions
	embedding         bool
	embed_options     engine.EmbeddingOptions = engine.EmbeddingOptions{ normalization: 2 }
	lora_files        []AdapterFile
	control_files     []engine.ControlVectorSource
	control_range     engine.ControlVectorOptions
	draft_model       string
	draft_options     engine.DraftModelOptions
	spec_types        []string
	ngram_options     engine.NgramDraftOptions
	ngram_k           engine.NgramMapOptions = engine.NgramMapOptions{ key_only: true }
	ngram_k4v         engine.NgramMapOptions
	ngram_mod         engine.NgramModOptions
	lookup_static     string
	lookup_dynamic    string
	dry_breakers      ?[]string
}

interface HistoryDrafter {
mut:
	propose(history []int) ![]int
	accept(count int)
}

fn budget_bytes(flag string, value string) !u64 {
	mib := strconv.parse_uint(value, 10, 44)!
	if mib == 0 {
		return error('${flag} must be positive')
	}
	return mib * (1024 * 1024)
}

fn parse_options(args []string) !Options {
	mut opts := Options{}
	mut explicit_cpu := false
	mut host_kv_set := false
	for i := 0; i < args.len; i++ {
		arg := args[i]
		match arg {
			'-h', '--help' {
				opts.help = true
				return opts
			}
			'--gpu' {
				explicit_cpu = false
				opts.engine.backend = .gpu
			}
			'--cpu-moe' { opts.engine.cpu_moe = true }
			'--gpu-attention' { opts.engine.gpu_attention = true }
			'--auto' { opts.predict = automatic_tokens }
			'--thinking' { opts.thinking = true }
			'--until-answer' { opts.until_answer = true }
			'--embedding', '--embeddings' { opts.embedding = true }
			'--audio-stream' { opts.audio_stream = true }
			'--no-display-prompt' { opts.no_display_prompt = true }
			'--no-warmup' { opts.no_warmup = true }
			'--no-mmap' { opts.engine.no_mmap = true }
			'--mlock' { opts.engine.mlock = true }
			'--single-turn', '-st', '--simple-io' {}
			'-fa', '--flash-attn' {
				if i + 1 < args.len && is_flash_attn_value(args[i + 1]) {
					i++
				}
			}
			'--control-vector-layer-range' {
				if i + 2 >= args.len {
					return error('${arg} requires START and END')
				}
				start := int(strconv.parse_int(args[i + 1], 10, 32)!)
				end := int(strconv.parse_int(args[i + 2], 10, 32)!)
				opts.control_range = engine.ControlVectorOptions{
					start_layer: if start > 0 { start } else { 1 }
					end_layer:   if end > 0 { end } else { 0 }
				}
				i += 2
			}
			'-m', '--model', '-a', '--alias', '-p', '--prompt', '--mmproj', '--image', '--audio',
			'--video',
			'--video-fps', '--video-timestamp-interval-ms', '--video-ffmpeg-bin-dir', '-n',
			'--n-predict',
			'-c',
			'--ctx-size', '-t', '--threads', '--temp',
			'--seed', '--top-k', '--top-p', '--min-p', '--min-keep', '--typical', '--typical-p',
			'--top-n-sigma', '--top-nsigma', '--xtc-probability', '--xtc-threshold',
			'--dynatemp-range',
			'--dynatemp-exp', '--repeat-last-n', '--repeat-penalty', '--frequency-penalty',
			'--presence-penalty', '--samplers', '--logit-bias', '--mirostat', '--mirostat-tau',
			'--mirostat-eta',
			'--dry-multiplier', '--dry-base', '--dry-allowed-length', '--dry-penalty-last-n',
			'--dry-sequence-breaker',
			'--adaptive-target', '--adaptive-decay',
			'--grammar', '--grammar-file', '--grammar-root', '--grammar-trigger-token',
			'--grammar-trigger-word',
			'-j', '--json-schema', '-jf', '--json-schema-file',
			'--pooling', '--embd-normalize', '--lora', '--lora-scaled', '--control-vector',
			'--control-vector-scaled',
			'--backend', '-ngl', '--n-gpu-layers', '--gpu-experts', '--host-kv-type',
			'--gpu-kv-type',
			'--model-draft', '-md',
			'--spec-draft-model',
			'--spec-draft-n-max',
			'--spec-draft-n-min', '--spec-draft-p-min', '--draft-p-min', '--spec-type',
			'--spec-draft-sampling', '--spec-ngram-simple-size-n', '--spec-ngram-simple-size-m',
			'--spec-ngram-map-k-size-n', '--spec-ngram-map-k-size-m', '--spec-ngram-map-k-min-hits',
			'--spec-ngram-map-k4v-size-n', '--spec-ngram-map-k4v-size-m',
			'--spec-ngram-map-k4v-min-hits',
			'--spec-ngram-mod-n-match', '--spec-ngram-mod-n-min', '--spec-ngram-mod-n-max',
			'--lookup-cache-static', '-lcs', '--lookup-cache-dynamic', '-lcd',
			'--model-budget-mib',
			'--host-weight-budget-mib',
			'--gpu-budget-mib', '--cache-budget-mib' {
				i++
				if i >= args.len {
					return error('${arg} requires a value')
				}
				value := args[i]
				match arg {
					'-m', '--model' { opts.model = value }
					'-a', '--alias' { opts.alias = value }
					'-p', '--prompt' { opts.prompt = value }
					'--mmproj' { opts.mmproj = value }
					'--image' { opts.media << MediaFile{ kind: .image, path: value } }
					'--audio' { opts.media << MediaFile{ kind: .audio, path: value } }
					'--video' { opts.media << MediaFile{ kind: .video, path: value } }
					'--video-fps' {
						fps := f32(strconv.atof64(value)!)
						if math.is_nan(fps) || math.is_inf(fps, 0) {
							return error('--video-fps requires a finite frame rate')
						}
						opts.video_options.fps = fps
					}
					'--video-timestamp-interval-ms' {
						opts.video_options.timestamp_interval_ms = strconv.parse_int(value, 10, 64)!
					}
					'--video-ffmpeg-bin-dir' { opts.video_options.bin_dir = value }
					'-n', '--n-predict' {
						opts.predict = if value == 'auto' || value == '-1' {
							automatic_tokens
						} else {
							int(strconv.parse_uint(value, 10, 31)!)
						}
					}
					'-c', '--ctx-size' {
						opts.context = int(strconv.parse_uint(value, 10, 31)!)
						if opts.context == 0 {
							return error('${arg} must be positive')
						}
					}
					'-t', '--threads' {
						t := int(strconv.parse_uint(value, 10, 31)!)
						if t == 0 {
							return error('${arg} must be positive')
						}
						opts.engine.threads = t
					}
					'--backend' {
						opts.engine.backend = engine.parse_backend(value)!
						explicit_cpu = opts.engine.backend == .cpu
					}
					'--host-kv-type' {
						if host_kv_set { return error('specify --host-kv-type only once') }
						host_kv_set = true
						opts.engine.host_kv_type = engine.parse_host_kv_type(value)!
					}
					'--gpu-kv-type' {
						if opts.engine.gpu_kv_type != none {
							return error('specify --gpu-kv-type only once')
						}
						opts.engine.gpu_kv_type = engine.parse_gpu_kv_type(value)!
					}
					'--gpu-experts' {
						if opts.engine.dynamic_experts || opts.engine.gpu_experts != none {
							return error('specify --gpu-experts only once')
						}
						if value == 'dynamic' {
							opts.engine.dynamic_experts = true
						} else {
							opts.engine.gpu_experts = parse_gpu_experts(value)!
						}
					}
					'-ngl', '--n-gpu-layers' {
						opts.engine.n_gpu_layers = parse_gpu_layers(value)!
					}
					'--model-draft', '-md', '--spec-draft-model' { opts.draft_model = value }
					'--spec-draft-n-max' {
						opts.draft_options.max_tokens = int(strconv.parse_uint(value, 10, 31)!)
					}
					'--spec-draft-n-min' {
						opts.draft_options.min_tokens = int(strconv.parse_uint(value, 10, 31)!)
					}
					'--spec-draft-sampling' {
						opts.draft_options.sampling = match value {
							'greedy' { engine.DraftSampling.greedy }
							'probabilistic' { engine.DraftSampling.probabilistic }
							else {
								return error('--spec-draft-sampling expects greedy or probabilistic')
							}
						}
					}
					'--spec-draft-p-min', '--draft-p-min' {
						probability := strconv.atof64(value)!
						if math.is_nan(probability) || probability < 0 || probability > 1 {
							return error('--spec-draft-p-min must be between 0 and 1')
						}
						opts.draft_options.min_probability = f32(probability)
					}
					'--spec-type' {
						for mode in value.split(',') {
							if mode !in ['draft-simple', 'ngram-simple', 'ngram-map-k', 'ngram-map-k4v',
								'ngram-mod', 'ngram-cache', 'none'] {
								return error('unsupported speculative decoding type ${mode}')
							}
							opts.spec_types << mode
						}
					}
					'--spec-ngram-simple-size-n', '--spec-ngram-simple-size-m' {
						size := int(strconv.parse_uint(value, 10, 31)!)
						if size < 1 || size > 1024 {
							return error('${arg} must be between 1 and 1024')
						}
						if arg == '--spec-ngram-simple-size-n' {
							opts.ngram_options.size_n = size
						} else {
							opts.ngram_options.size_m = size
						}
					}
					'--spec-ngram-map-k-size-n', '--spec-ngram-map-k-size-m',
					'--spec-ngram-map-k-min-hits', '--spec-ngram-map-k4v-size-n',
					'--spec-ngram-map-k4v-size-m', '--spec-ngram-map-k4v-min-hits' {
						mut settings := if arg.starts_with('--spec-ngram-map-k4v-') {
							&opts.ngram_k4v
						} else {
							&opts.ngram_k
						}
						count := int(strconv.parse_uint(value, 10, 16)!)
						if arg.ends_with('-min-hits') {
							if count < 1 {
								return error('${arg} must be positive')
							}
							settings.min_hits = count
						} else {
							if count < 1 || count > 1024 {
								return error('${arg} must be between 1 and 1024')
							}
							if arg.ends_with('-size-n') {
								settings.size_n = count
							} else {
								settings.size_m = count
							}
						}
					}
					'--spec-ngram-mod-n-match', '--spec-ngram-mod-n-min', '--spec-ngram-mod-n-max' {
						count := int(strconv.parse_uint(value, 10, 31)!)
						if count > 1024 || (arg == '--spec-ngram-mod-n-match' && count == 0) {
							return error('invalid ${arg}: n-gram sizes must be within 0 to 1024 with a positive match length')
						}
						match arg {
							'--spec-ngram-mod-n-match' { opts.ngram_mod.n_match = count }
							'--spec-ngram-mod-n-min' { opts.ngram_mod.n_min = count }
							else { opts.ngram_mod.n_max = count }
						}
					}
					'--lookup-cache-static', '-lcs' { opts.lookup_static = value }
					'--lookup-cache-dynamic', '-lcd' { opts.lookup_dynamic = value }
					'--lora', '--lora-scaled' {
						for item in value.split(',') {
							opts.lora_files << parse_adapter_file(arg, item)!
						}
					}
					'--control-vector', '--control-vector-scaled' {
						for item in value.split(',') {
							file := parse_adapter_file(arg, item)!
							opts.control_files << engine.ControlVectorSource{ path: file.path, scale: file.scale }
						}
					}
					'--grammar' { opts.grammar = value }
					'--grammar-file' { opts.grammar_file = value }
					'-j', '--json-schema' { opts.schema = value }
					'-jf', '--json-schema-file' { opts.schema_file = value }
					'--grammar-root' { opts.grammar_root = value }
					'--grammar-trigger-token' {
						opts.triggers.trigger_tokens << int(strconv.parse_uint(value, 10, 31)!)
					}
					'--grammar-trigger-word' { opts.triggers.trigger_words << value }
					'--pooling' {
						opts.embed_options.pooling = engine.parse_embedding_pooling(value)!
					}
					'--embd-normalize' {
						norm := int(strconv.parse_int(value, 10, 32)!)
						if norm < -1 {
							return error('--embd-normalize must be -1 or greater')
						}
						opts.embed_options.normalization = norm
					}
					'--model-budget-mib' { opts.engine.max_model_bytes = budget_bytes(arg, value)! }
					'--host-weight-budget-mib' {
						opts.engine.max_decoded_weight_bytes = budget_bytes(arg, value)!
					}
					'--gpu-budget-mib' {
						opts.engine.max_gpu_weight_bytes = budget_bytes(arg, value)!
					}
					'--cache-budget-mib' { opts.engine.max_cache_bytes = budget_bytes(arg, value)! }
					else { parse_sampler_option(mut opts, arg, value)! }
				}
			}
			else { return error('unknown argument ${arg}') }
		}
	}
	if opts.model == '' {
		return error('specify a model with --model')
	}
	opts.engine.validate_kv_types()!
	has_experts := opts.engine.dynamic_experts || opts.engine.gpu_experts != none
	if has_experts && opts.engine.cpu_moe {
		return error('--gpu-experts cannot be combined with --cpu-moe')
	}
	if opts.engine.gpu_attention || has_experts {
		layers := opts.engine.n_gpu_layers or { 0 }
		if layers == 0 {
			return error('--gpu-experts and --gpu-attention require --n-gpu-layers auto or a positive count')
		}
	}
	if layers := opts.engine.n_gpu_layers {
		if layers == 0 {
			opts.engine.backend = .cpu
		} else if explicit_cpu {
			return error('--backend cpu requires --n-gpu-layers 0')
		} else if opts.engine.backend == .cpu {
			opts.engine.backend = .gpu
		}
	} else if opts.engine.cpu_moe {
		return error('--cpu-moe requires --n-gpu-layers')
	}
	if opts.audio_stream && !opts.media.any(it.kind == .audio) {
		return error('--audio-stream requires --audio')
	}
	has_media := opts.media.len > 0
	if has_media != (opts.mmproj != '') {
		return error('pair --mmproj with --image, --audio or --video')
	}
	if has_media && opts.draft_model != '' {
		return error('media prompts cannot use a separate draft model')
	}
	if 'draft-simple' in opts.spec_types && opts.draft_model == '' {
		return error('draft-simple requires --model-draft')
	}
	if (opts.lookup_static != '' || opts.lookup_dynamic != '') && 'ngram-cache' !in opts.spec_types {
		return error('lookup cache paths require --spec-type ngram-cache')
	}
	constraints := [opts.grammar, opts.grammar_file, opts.schema, opts.schema_file].filter(it != none).len
	if constraints > 1 {
		return error('use only one of --grammar, --grammar-file, --json-schema and --json-schema-file')
	}
	if constraints == 0
		&& (opts.triggers.trigger_tokens.len > 0 || opts.triggers.trigger_words.len > 0) {
		return error('grammar triggers require a grammar or JSON Schema')
	}
	return opts
}

fn parse_gpu_experts(value string) ![]int {
	mut ids := []int{}
	if value == 'auto' { return ids }
	for item in value.split(',') {
		if item.len == 0 || !item.bytes().all(it.is_digit()) {
			return error('--gpu-experts expects auto, dynamic or comma-separated zero-based IDs')
		}
		id := int(strconv.parse_uint(item, 10, 31)!)
		if id in ids || id >= 256 { return error('invalid or duplicate GPU expert ID') }
		ids << id
	}
	return ids
}

fn parse_gpu_layers(value string) !int {
	if value == 'auto' {
		return -1
	}
	if value.len == 0 || !value.is_int() || value[0] < `0` || value[0] > `9` {
		return error('--n-gpu-layers expects a non-negative integer or auto')
	}
	return int(strconv.parse_uint(value, 10, 31)!)
}

fn parse_adapter_file(flag string, value string) !AdapterFile {
	if value == '' {
		return error('${flag} path must not be empty')
	}
	if !flag.ends_with('-scaled') {
		return AdapterFile{ path: value }
	}
	split := value.last_index(':') or { return error('${flag} expects PATH:SCALE') }
	if split == 0 || split == value.len - 1 {
		return error('${flag} expects PATH:SCALE')
	}
	scale := f32(strconv.atof64(value[split + 1..])!)
	if math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('${flag} scale must be finite')
	}
	return AdapterFile{ path: value[..split], scale: scale }
}

fn run(opts Options) ! {
	mut model := engine.open_model(opts.model, opts.engine)!
	defer {
		model.close() or { eprintln('llama-v: ${err}') }
	}
	architecture := model.architecture()
	opts.validate_media_model(architecture)!
	mut context := if opts.context == 0 { model.context_limit() } else { opts.context }
	if context > model.context_limit() {
		return error('--ctx-size exceeds the model context (${model.context_limit()})')
	}
	mut loras := []engine.LoraSelection{cap: opts.lora_files.len}
	for entry in opts.lora_files {
		adapter := model.load_lora(entry.path)!
		loras << engine.LoraSelection{ adapter: adapter, scale: entry.scale }
	}
	control_vector := if opts.control_files.len > 0 {
		model.load_control_vectors(opts.control_files, opts.control_range)!
	} else {
		&engine.ControlVector(unsafe { nil })
	}
	if opts.embedding {
		embedding_options := engine.EmbeddingOptions{ ...opts.embed_options, loras: loras, control_vector: control_vector }
		rows := if opts.media.len > 0 {
			prompt := prepare_cli_embedding_prompt(mut model, opts.prompt, opts.mmproj, opts.media,
				context, opts.video_options,
				stream: opts.audio_stream
			)!
			model.embed_media_prompt(prompt, embedding_options)!
		} else {
			tokens := model.tokenize(opts.prompt, context)!
			model.embed(tokens, embedding_options)!
		}
		println(json2.encode(rows))
		return
	}
	images := opts.media.filter(it.kind == .image).map(it.path)
	audio := opts.media.filter(it.kind == .audio).map(it.path)
	gemma4_media := architecture == 'gemma4' && opts.media.len > 0
	mut grammar := if source := opts.grammar {
		model.new_grammar(source, opts.grammar_root, opts.triggers)!
	} else if path := opts.grammar_file {
		model.new_grammar(os.read_file(path)!, opts.grammar_root, opts.triggers)!
	} else if schema := opts.schema {
		model.new_grammar(engine.json_schema_to_grammar(schema)!, opts.grammar_root, opts.triggers)!
	} else if path := opts.schema_file {
		model.new_grammar(engine.json_schema_to_grammar(os.read_file(path)!)!, opts.grammar_root,
			opts.triggers)!
	} else {
		&engine.Grammar(unsafe { nil })
	}
	prompt_text := if gemma4_media {
		text := prepare_prompt(opts.prompt, architecture, opts.thinking || opts.until_answer)!
		gemma4_media_prompt_text(text, opts.media.len)
	} else if audio.len > 0 {
		audio_prompt_text(opts.prompt, audio.len)
	} else {
		prepare_prompt(opts.prompt, architecture, opts.thinking || opts.until_answer)!
	}
	predict := opts.predict or { if opts.until_answer { automatic_tokens } else { 32 } }
	automatic := predict == automatic_tokens
	if automatic {
		// The last generated token is printed without writing it to the cache.
		context = int(math.min(i64(context), model.max_cache_positions() + 1))
		if context < 2 {
			return error('inference cache has no room for a prompt and generated tokens')
		}
	}
	media_prompt := if gemma4_media {
		?engine.MediaPrompt(prepare_cli_media_prompt(mut model, prompt_text, opts.mmproj,
			opts.media, context, opts.video_options,
			stream: opts.audio_stream
		)!)
	} else {
		none
	}
	image_prompt := if !gemma4_media && images.len > 0 {
		?engine.ImagePrompt(prepare_cli_image_prompt(mut model, prompt_text, opts.mmproj, images,
			context)!)
	} else {
		none
	}
	audio_prompt := if !gemma4_media && audio.len > 0 {
		?engine.AudioPrompt(prepare_cli_audio_prompt(mut model, prompt_text, opts.mmproj, audio,
			context)!)
	} else {
		none
	}
	prompt := if prepared := media_prompt {
		prepared.tokens()
	} else if prepared := image_prompt {
		prepared.tokens()
	} else if prepared := audio_prompt {
		prepared.tokens()
	} else {
		model.tokenize(prompt_text, context)!
	}
	prompt_positions := if prepared := media_prompt {
		prepared.token_count()
	} else if prepared := image_prompt {
		prepared.token_count()
	} else if prepared := audio_prompt {
		prepared.token_count()
	} else {
		prompt.len
	}
	if prompt_positions == 0 {
		return error('provide a prompt that produces at least one token')
	}
	steps := if automatic {
		context - prompt_positions
	} else {
		math.min(predict, context - prompt_positions)
	}
	closing := if opts.until_answer { thinking_closure(mut model, steps)! } else { []int{} }
	if steps == 0 {
		if !opts.no_display_prompt {
			println(prompt_text)
		}
		if automatic {
			eprintln('llama-v: generation reached the context limit (${context} tokens)')
		}
		return
	}
	mut sampling := opts.sampling
	if sampling.repeat_last_n == -1 {
		sampling.repeat_last_n = context
	}
	if stages := sampling.order {
		if engine.SamplerStage.infill in stages {
			sampling.infill_vocab = model.infill_vocabulary()!
		}
	}
	if sampling.dry.multiplier != 0 && sampling.dry.last_n > 0 {
		use_dry := if stages := sampling.order {
			engine.SamplerStage.dry in stages
		} else {
			sampling.mirostat == 0
		}
		if use_dry {
			breakers := opts.dry_breakers or { ['\n', ':', '"', '*'] }
			sampling.dry.breakers = model.dry_breakers(breakers)!
		}
	}
	mut sampler := engine.new_sampler(sampling)!
	for id in prompt {
		sampler.accept(id)
	}
	cache_positions := prompt_positions + steps - 1
	mut session := model.new_context(cache_positions, control_vector: control_vector)!
	if opts.engine.host_kv_type != .fp32 && opts.engine.n_gpu_layers == none {
		mib := f64(session.cache_bytes()) / (1024 * 1024)
		eprintln('Host KV (${opts.engine.host_kv_type.label()}) + recurrent state: ${mib:.2f} MiB for ${cache_positions} positions')
	}
	defer {
		if opts.engine.dynamic_experts || opts.engine.gpu_experts != none {
			stats := session.expert_stats()
			mode := if opts.engine.dynamic_experts { 'Dynamic' } else { 'Static' }
			mib := f64(stats.uploaded_bytes) / (1024 * 1024)
			eprintln('${mode} experts: ${stats.gpu_routes} GPU routes, ${stats.cpu_routes} CPU routes, ${stats.replacements} replacements, ${mib:.2f} MiB of replacement uploads')
		}
		session.close()
	}
	mut logits := if prepared := media_prompt {
		session.decode_media_prompt(prepared, loras)!
	} else if prepared := image_prompt {
		session.decode_image_prompt(prepared, loras)!
	} else if prepared := audio_prompt {
		session.decode_audio_prompt(prepared, loras)!
	} else {
		session.decode_prompt(prompt, loras)!
	}
	mut draft_model := &engine.Model(unsafe { nil })
	mut draft := &engine.DraftContext(unsafe { nil })
	defer {
		if !isnil(draft) {
			draft.close()
		}
		if !isnil(draft_model) {
			draft_model.close() or { eprintln('llama-v: ${err}') }
		}
	}
	if (opts.spec_types.len == 0 || 'draft-simple' in opts.spec_types)
		&& opts.draft_model != '' && opts.draft_options.max_tokens > 0 {
		draft_model = engine.open_model(opts.draft_model, opts.engine)!
		draft = draft_model.new_draft_context(session, prompt, opts.draft_options)!
	}
	// Leave room for the closing marker and a share of the budget for the answer.
	thinking_steps := math.min(thinking_token_limit, (steps - closing.len) * 3 / 4)
	mut thinking := opts.until_answer
	mut closing_index := -1
	mut answered := false
	mut ended := false
	mut answer_output := AnswerOutput{}
	simple_ngram := 'ngram-simple' in opts.spec_types
	mut history_drafters := []HistoryDrafter{cap: 4}
	for mode in ['ngram-map-k', 'ngram-map-k4v'] {
		if mode in opts.spec_types {
			settings := if mode == 'ngram-map-k' { opts.ngram_k } else { opts.ngram_k4v }
			mut index := engine.new_ngram_map(settings)!
			index.begin(prompt.len - 1)!
			history_drafters << index
		}
	}
	if 'ngram-mod' in opts.spec_types {
		mut index := engine.new_ngram_mod(opts.ngram_mod)!
		index.begin(prompt[..prompt.len - 1])
		history_drafters << index
	}
	mut lookup_cache := &engine.NgramCache(unsafe { nil })
	if 'ngram-cache' in opts.spec_types {
		lookup_cache = engine.new_ngram_cache(
			static_path:  opts.lookup_static
			dynamic_path: opts.lookup_dynamic
		)!
		history_drafters << lookup_cache
	}
	if !opts.no_display_prompt {
		print(prompt_text)
		flush_stdout()
	}
	use_ngram := simple_ngram || history_drafters.len > 0
	mut history := if use_ngram { prompt.clone() } else { []int{} }
	mut verified_tokens := []int{}
	mut verified_index := 0
	mut single_token := [0]
	for i in 0 .. steps {
		if thinking && closing_index == -1 && i >= thinking_steps {
			closing_index = 0
		}
		// The last printable token can use the current logits without another
		// cache slot. Reserve it for the ordinary path, as with a single model.
		if verified_index == verified_tokens.len && steps - i > 2 && closing_index < 0 && !thinking {
			mut proposal := if simple_ngram {
				engine.ngram_draft(history, opts.ngram_options)!
			} else {
				[]int{}
			}
			mut proposed_by := -1
			for i, mut index in history_drafters {
				if proposal.len > 0 {
					break
				}
				proposal = index.propose(history)!
				if proposal.len > 0 {
					proposed_by = i
				}
			}
			if proposal.len > 0 {
				length := math.min(proposal.len, steps - i - 2)
				result := session.verify_draft(proposal[..length], mut sampler, grammar: grammar)!
				if proposed_by >= 0 {
					history_drafters[proposed_by].accept(result.accepted)
				}
				verified_tokens = result.tokens
				verified_index = 0
				if !isnil(draft) {
					draft.advance(result.tokens[..result.tokens.len - int(result.ended)])!
				}
			} else if !isnil(draft) && draft.active() {
				result := draft.step(mut session, mut sampler,
					max_output_tokens: steps - i - 1
					grammar:           grammar
				)!
				verified_tokens = result.tokens
				verified_index = 0
			}
		}
		verified := verified_index < verified_tokens.len
		mut id := if verified {
			token := verified_tokens[verified_index]
			verified_index++
			token
		} else if closing_index >= 0 {
			closing[closing_index]
		} else {
			if !isnil(grammar) {
				grammar.apply(mut logits)!
			}
			sampler.sample(logits)!
		}
		if closing_index == -1 && model.is_end(id) {
			if !thinking {
				ended = true
				break
			}
			closing_index = 0
			id = closing[0]
		}
		if !verified && !isnil(grammar) {
			grammar.accept(id)!
		}
		piece := model.token_piece(id)
		mut visible := piece
		mut repeated := false
		if closing_index >= 0 {
			closing_index++
			if closing_index == closing.len {
				closing_index = -1
				thinking = false
			}
		} else if opts.until_answer && model.token_label(id) == thinking_end {
			// Some models repeat the closing marker after generating their answer.
			if answered {
				ended = true
				break
			}
			thinking = false
		} else if opts.until_answer && !thinking {
			answered = answered || piece.trim_space() != ''
			visible, repeated = answer_output.push(id, piece)
		}
		if visible != '' {
			print(visible)
			flush_stdout()
		}
		if repeated {
			ended = true
			eprintln('llama-v: stopped at a repeated answer')
			break
		}
		if use_ngram {
			history << id
		}
		if verified {
			if verified_index == verified_tokens.len && i + 1 < steps {
				logits = session.logits()!
			}
		} else {
			sampler.accept(id)
			if i + 1 < steps {
				logits = session.decode_step(id)!
				if !isnil(draft) {
					single_token[0] = id
					draft.advance(single_token)!
				}
			}
		}
	}
	println(answer_output.tail())
	if opts.until_answer && !answered {
		return error('the model stopped before generating an answer after </think>')
	}
	if !isnil(lookup_cache) {
		lookup_cache.save()!
	}
	if !ended && (automatic || opts.until_answer) {
		if steps == context - prompt.len {
			eprintln('llama-v: generation reached the context limit (${context} tokens)')
		} else {
			eprintln('llama-v: generation reached the output limit (${steps} tokens)')
		}
	}
}

fn main() {
	mode, raw_args := detect_cli_mode(os.args[0], os.args[1..])
	match mode {
		.server {
			run_server_cli(raw_args) or {
				eprintln('llama-server: ${err}\n${server_usage}')
				exit(2)
			}
			return
		}
		.bench {
			run_bench_cli(raw_args) or {
				eprintln('llama-bench: ${err}\n${bench_usage}')
				exit(2)
			}
			return
		}
		.tokenize {
			run_tokenize_cli(raw_args) or {
				eprintln('llama-tokenize: ${err}\n${tokenize_usage}')
				exit(2)
			}
			return
		}
		.embedding {
			mut emb_args := ['--embedding']
			emb_args << raw_args
			opts := parse_options(emb_args) or {
				eprintln('llama-embedding: ${err}\n${usage}')
				exit(2)
			}
			if opts.help {
				println(usage)
				return
			}
			run(opts) or {
				eprintln('llama-embedding: ${err}')
				exit(1)
			}
			return
		}
		.cli {}
	}
	opts := parse_options(raw_args) or {
		eprintln('llama-v: ${err}\n${usage}')
		exit(2)
	}
	if opts.help {
		println(usage)
		return
	}
	run(opts) or {
		eprintln('llama-v: ${err}')
		exit(1)
	}
}
