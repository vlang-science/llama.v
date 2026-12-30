module main

import json2
import os

fn test_parse_bench_options() ! {
	opts := parse_bench_options([
		'-m',
		'models/stories260K.gguf',
		'-p',
		'32,64',
		'-n',
		'64,128',
		'-r',
		'3',
		'-t',
		'1,2',
		'-ngl',
		'0',
		'-o',
		'json',
		'--no-mmap',
		'--mlock',
		'--no-warmup',
	])!
	assert opts.model == 'models/stories260K.gguf'
	assert opts.n_prompts == [32, 64]
	assert opts.n_gens == [64, 128]
	assert opts.repetitions == 3
	assert opts.threads == [1, 2]
	assert opts.output == 'json'
	assert opts.engine.no_mmap
	assert opts.engine.mlock
	assert opts.no_warmup
}

fn test_llama_bench_runs_and_formats_md_json_csv() ! {
	model_path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	opts := parse_bench_options([
		'-m',
		model_path,
		'-p',
		'32',
		'-n',
		'64',
		'-r',
		'3',
		'-t',
		'1',
		'-o',
		'md',
	])!
	rows := run_bench(opts)!
	assert rows.len == 2
	assert rows[0].test_name == 'pp32'
	assert rows[0].n_prompt == 32
	assert rows[0].avg_ts > 0
	assert rows[0].samples_ts.len == 3
	assert rows[1].test_name == 'tg64'
	assert rows[1].n_gen == 64
	assert rows[1].avg_ts > 0
	assert rows[1].samples_ts.len == 3

	md := format_bench_output(rows, 'md')!
	assert md.contains('| model | size | params | backend | threads | test | t/s |')
	assert md.contains('| pp32 |')
	assert md.contains('| tg64 |')
	assert md.contains('±')

	json_text := format_bench_output(rows, 'json')!
	decoded := json2.decode[json2.Any](json_text)!
	arr := decoded as []json2.Any
	assert arr.len == 2

	csv := format_bench_output(rows, 'csv')!
	assert csv.starts_with('model,size,params,backend,threads,test,avg_ts,stddev_ts\n')
	assert csv.contains(',pp32,')
	assert csv.contains(',tg64,')
}
