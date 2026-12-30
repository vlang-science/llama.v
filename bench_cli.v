module main

import engine
import json2
import math
import os
import runtime
import strconv
import strings
import time

const bench_usage = 'Usage: llama-bench -m MODEL.gguf [options]
   or: llama-v bench -m MODEL.gguf [options]

  -m, --model PATH          GGUF model path (required)
  -p, --n-prompt LIST       Comma-separated prompt lengths for ppN tests (default: 512)
  -n, --n-gen LIST          Comma-separated generation lengths for tgN tests (default: 128)
  -r, --repetitions N       Timed repetitions per test (default: 5)
  -t, --threads LIST        Comma-separated CPU thread counts (default: auto)
 -ngl, --n-gpu-layers N     GPU offload layers (0 = CPU, >0 or auto = GPU)
      --backend NAME        Backend: cpu, vulkan, cuda, metal, or opencl
      --gpu                 Select first compiled GPU backend
  -c, --ctx-size N          Context size override
  -o, --output FORMAT       Output format: md (default), json, or csv
  -fa, --flash-attn [MODE]  Accepted for llama.cpp compatibility
      --no-mmap             Read model files into RAM instead of memory-mapping
      --mlock               Lock model pages in RAM (best-effort)
      --no-warmup           Skip warmup pass before timing
  -h, --help                Show benchmark usage'

struct BenchOptions {
mut:
	model       string
	n_prompts   []int = [512]
	n_gens      []int = [128]
	repetitions int   = 5
	threads     []int
	ctx_size    int
	output      string = 'md'
	no_warmup   bool
	engine      engine.ModelOptions
	help        bool
}

struct BenchRow {
	model_filename string
	model_type     string
	model_size     u64
	model_n_params u64
	backend        string
	n_threads      int
	n_prompt       int
	n_gen          int
	test_name      string
	avg_ts         f64
	stddev_ts      f64
	samples_ts     []f64
}

fn parse_int_list(flag string, value string) ![]int {
	mut out := []int{}
	for item in value.split(',') {
		trimmed := item.trim_space()
		if trimmed == '' {
			return error('${flag} contains an empty entry')
		}
		v := int(strconv.parse_uint(trimmed, 10, 31)!)
		out << v
	}
	if out.len == 0 {
		return error('${flag} requires at least one integer')
	}
	return out
}

fn parse_bench_options(args []string) !BenchOptions {
	mut opts := BenchOptions{}
	mut explicit_cpu := false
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
			'--no-warmup' {
				opts.no_warmup = true
			}
			'--no-mmap' {
				opts.engine.no_mmap = true
			}
			'--mlock' {
				opts.engine.mlock = true
			}
			'-fa', '--flash-attn' {
				if i + 1 < args.len && is_flash_attn_value(args[i + 1]) {
					i++
				}
			}
			'-m', '--model', '-p', '--n-prompt', '-n', '--n-gen', '-r', '--repetitions', '-t',
			'--threads', '-ngl', '--n-gpu-layers', '--backend', '-c', '--ctx-size', '-o', '--output' {
				i++
				if i >= args.len {
					return error('${arg} requires a value')
				}
				value := args[i]
				match arg {
					'-m', '--model' {
						opts.model = value
					}
					'-p', '--n-prompt' {
						opts.n_prompts = parse_int_list(arg, value)!
					}
					'-n', '--n-gen' {
						opts.n_gens = parse_int_list(arg, value)!
					}
					'-r', '--repetitions' {
						reps := int(strconv.parse_uint(value, 10, 31)!)
						if reps == 0 {
							return error('${arg} must be positive')
						}
						opts.repetitions = reps
					}
					'-t', '--threads' {
						ts := parse_int_list(arg, value)!
						for t in ts {
							if t == 0 {
								return error('${arg} values must be positive')
							}
						}
						opts.threads = ts
					}
					'-ngl', '--n-gpu-layers' {
						opts.engine.n_gpu_layers = parse_gpu_layers(value)!
					}
					'--backend' {
						opts.engine.backend = engine.parse_backend(value)!
						explicit_cpu = opts.engine.backend == .cpu
					}
					'-c', '--ctx-size' {
						ctx := int(strconv.parse_uint(value, 10, 31)!)
						if ctx == 0 {
							return error('${arg} must be positive')
						}
						opts.ctx_size = ctx
					}
					'-o', '--output' {
						if value !in ['md', 'json', 'csv'] {
							return error('--output must be md, json, or csv')
						}
						opts.output = value
					}
					else {}
				}
			}
			else {
				return error('unknown bench argument ${arg}')
			}
		}
	}
	if opts.model == '' {
		return error('specify a model with -m / --model')
	}
	if layers := opts.engine.n_gpu_layers {
		if layers == 0 {
			opts.engine.backend = .cpu
		} else if explicit_cpu {
			return error('--backend cpu requires --n-gpu-layers 0')
		} else if opts.engine.backend == .cpu {
			opts.engine.backend = .gpu
		}
	}
	return opts
}

fn bench_mean_stddev(samples []f64) (f64, f64) {
	if samples.len == 0 {
		return 0.0, 0.0
	}
	mut sum := 0.0
	for s in samples {
		sum += s
	}
	mean := sum / f64(samples.len)
	if samples.len == 1 {
		return mean, 0.0
	}
	mut sq := 0.0
	for s in samples {
		diff := s - mean
		sq += diff * diff
	}
	return mean, math.sqrt(sq / f64(samples.len - 1))
}

fn format_bytes_human(bytes u64) string {
	mib := f64(bytes) / (1024.0 * 1024.0)
	if mib >= 1024.0 {
		return '${mib / 1024.0:.2f} GiB'
	}
	return '${mib:.2f} MiB'
}

fn format_params_human(params u64) string {
	if params >= 1_000_000_000 {
		return '${f64(params) / 1_000_000_000.0:.2f} B'
	}
	if params >= 1_000_000 {
		return '${f64(params) / 1_000_000.0:.2f} M'
	}
	if params >= 1_000 {
		return '${f64(params) / 1_000.0:.2f} K'
	}
	return '${params}'
}

fn build_synthetic_prompt(vocab_size int, bos int, count int) []int {
	mut tokens := []int{cap: count}
	if count == 0 {
		return tokens
	}
	first := if bos >= 0 && bos < vocab_size { bos } else { 0 }
	tokens << first
	usable := math.max(1, vocab_size - 2)
	for i in 1 .. count {
		tokens << 1 + (i * 37) % usable
	}
	return tokens
}

fn run_bench(opts BenchOptions) ![]BenchRow {
	thread_list := if opts.threads.len > 0 { opts.threads } else { [0] }
	mut rows := []BenchRow{}
	for requested_threads in thread_list {
		mut model_opts := opts.engine
		model_opts.threads = requested_threads
		mut model := engine.open_model(opts.model, model_opts)!
		defer {
			model.close() or {}
		}
		ctx_limit := model.context_limit()
		max_cache := model.max_cache_positions()
		effective_limit := if max_cache > 0 {
			int(math.min(i64(ctx_limit), max_cache))
		} else {
			ctx_limit
		}
		mut max_needed := 4
		for p in opts.n_prompts {
			if p > max_needed {
				max_needed = p
			}
		}
		for g in opts.n_gens {
			if g + 1 > max_needed {
				max_needed = g + 1
			}
		}
		ctx_size := if opts.ctx_size > 0 {
			math.min(opts.ctx_size, effective_limit)
		} else {
			math.min(max_needed + 4, effective_limit)
		}
		mut ctx := model.new_context(ctx_size)!
		defer {
			ctx.close()
		}
		actual_threads := if requested_threads > 0 {
			requested_threads
		} else {
			math.min(runtime.nr_cpus(), 12)
		}
		model_type := '${model.architecture()} ${format_params_human(model.param_count())} ${model.file_type_name()}'
		backend_name := model.active_backend_name()
		vocab_size := model.vocab_size()
		bos := model.bos_token()

		if !opts.no_warmup {
			warm := build_synthetic_prompt(vocab_size, bos, math.min(4, ctx_size))
			ctx.reset()!
			ctx.decode(warm)!
			ctx.reset()!
		}

		// Prompt processing benchmarks (ppN)
		for raw_p in opts.n_prompts {
			if raw_p <= 0 {
				continue
			}
			p := math.min(raw_p, ctx_size)
			tokens := build_synthetic_prompt(vocab_size, bos, p)
			mut samples := []f64{cap: opts.repetitions}
			for _ in 0 .. opts.repetitions {
				ctx.reset()!
				sw := time.new_stopwatch()
				ctx.decode(tokens)!
				elapsed_s := f64(sw.elapsed().nanoseconds()) / 1_000_000_000.0
				if elapsed_s > 0 {
					samples << f64(p) / elapsed_s
				}
			}
			avg, stddev := bench_mean_stddev(samples)
			rows << BenchRow{
				model_filename: os.base(opts.model)
				model_type:     model_type
				model_size:     model.file_size_bytes()
				model_n_params: model.param_count()
				backend:        backend_name
				n_threads:      actual_threads
				n_prompt:       p
				n_gen:          0
				test_name:      'pp${p}'
				avg_ts:         avg
				stddev_ts:      stddev
				samples_ts:     samples
			}
		}

		// Token generation benchmarks (tgN)
		mut sampler := engine.new_sampler()!
		for raw_g in opts.n_gens {
			if raw_g <= 0 {
				continue
			}
			g := math.min(raw_g, math.max(1, ctx_size - 1))
			seed_tok := if bos >= 0 && bos < vocab_size { bos } else { 0 }
			mut samples := []f64{cap: opts.repetitions}
			for _ in 0 .. opts.repetitions {
				ctx.reset()!
				mut logits := ctx.decode_step(seed_tok)!
				sw := time.new_stopwatch()
				for step in 0 .. g {
					id := sampler.sample(logits)!
					if step + 1 < g {
						logits = ctx.decode_step(id)!
					}
				}
				elapsed_s := f64(sw.elapsed().nanoseconds()) / 1_000_000_000.0
				if elapsed_s > 0 {
					samples << f64(g) / elapsed_s
				}
			}
			avg, stddev := bench_mean_stddev(samples)
			rows << BenchRow{
				model_filename: os.base(opts.model)
				model_type:     model_type
				model_size:     model.file_size_bytes()
				model_n_params: model.param_count()
				backend:        backend_name
				n_threads:      actual_threads
				n_prompt:       0
				n_gen:          g
				test_name:      'tg${g}'
				avg_ts:         avg
				stddev_ts:      stddev
				samples_ts:     samples
			}
		}
	}
	return rows
}

fn format_bench_output(rows []BenchRow, format string) !string {
	match format {
		'json' {
			return json2.encode(rows)
		}
		'csv' {
			mut b := strings.new_builder(256)
			b.write_string('model,size,params,backend,threads,test,avg_ts,stddev_ts\n')
			for r in rows {
				b.write_string('"${r.model_type}","${format_bytes_human(r.model_size)}","${format_params_human(r.model_n_params)}","${r.backend}",${r.n_threads},${r.test_name},${r.avg_ts:.2f},${r.stddev_ts:.2f}\n')
			}
			return b.str()
		}
		else {
			mut b := strings.new_builder(256)
			b.write_string('| model | size | params | backend | threads | test | t/s |\n')
			b.write_string('| --- | ---: | ---: | --- | ---: | --- | ---: |\n')
			for r in rows {
				b.write_string('| ${r.model_type} | ${format_bytes_human(r.model_size)} | ${format_params_human(r.model_n_params)} | ${r.backend} | ${r.n_threads} | ${r.test_name} | ${r.avg_ts:.2f} ± ${r.stddev_ts:.2f} |\n')
			}
			return b.str()
		}
	}
}

fn run_bench_cli(args []string) ! {
	opts := parse_bench_options(args)!
	if opts.help {
		println(bench_usage)
		return
	}
	rows := run_bench(opts)!
	print(format_bench_output(rows, opts.output)!)
}
