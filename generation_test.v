module main

fn test_prepare_qwen35_thinking_prompt() ! {
	question := '2+2を答えて下さい。'
	chat := '<|im_start|>user\n${question}<|im_end|>\n<|im_start|>assistant\n'
	assert prepare_prompt(question, 'qwen35', true)! == chat + '<think>\n'
	assert prepare_prompt(chat, 'qwen35', true)! == chat + '<think>\n'
	assert prepare_prompt(chat + '<think>\n', 'qwen35', true)! == chat + '<think>\n'
	assert prepare_prompt(chat + '\\<think>\n', 'qwen35', false)! == chat + '<think>\n'
	assert prepare_prompt(chat + '\\<think>\n', 'qwen2', false)! == chat + '\\<think>\n'
	assert prepare_prompt('Use \\<think> in this example', 'qwen35', false)! == 'Use \\<think> in this example'
}

fn test_select_automatic_or_fixed_generation() ! {
	assert parse_options(['-m', 'model.gguf'])!.predict == none
	assert parse_options(['-m', 'model.gguf', '-n', 'auto'])!.predict? == automatic_tokens
	assert parse_options(['-m', 'model.gguf', '--auto'])!.predict? == automatic_tokens
	opts := parse_options(['-m', 'model.gguf', '--until-answer', '-n', '128'])!
	assert opts.until_answer
	assert opts.predict? == 128
}

fn test_select_projection_backend() ! {
	assert parse_options(['-m', 'model.gguf'])!.engine.backend == .cpu
	assert parse_options(['-m', 'model.gguf', '--gpu'])!.engine.backend == .gpu
	assert parse_options(['-m', 'model.gguf', '--backend', 'vulkan'])!.engine.backend == .vulkan
	assert parse_options(['-m', 'model.gguf', '--gpu', '--backend', 'cuda'])!.engine.backend == .cuda
	assert parse_options(['-m', 'model.gguf', '--backend', 'opencl'])!.engine.backend == .opencl
}

fn test_layer_offload_options() ! {
	assert parse_options(['-m', 'm', '--gpu'])!.engine.n_gpu_layers == none
	fixed := parse_options(['-m', 'm', '--n-gpu-layers', '24', '--cpu-moe'])!
	assert fixed.engine.n_gpu_layers? == 24 && fixed.engine.backend == .gpu && fixed.engine.cpu_moe
	auto := parse_options(['-m', 'm', '--backend', 'cuda', '--n-gpu-layers', 'auto'])!
	assert auto.engine.n_gpu_layers? == -1 && auto.engine.backend == .cuda
	assert parse_options(['-m', 'm', '--n-gpu-layers', '0', '--gpu'])!.engine.backend == .cpu
	for value in ['', '-1', '+1', '1.5', 'x', '2147483648'] {
		parse_options(['-m', 'm', '--n-gpu-layers', value]) or { continue }
		assert false, 'accepted invalid --n-gpu-layers ${value}'
	}
	parse_options(['-m', 'm', '--backend', 'cpu', '--n-gpu-layers', '1']) or {
		assert err.msg().contains('--backend cpu')
		return
	}
	assert false, 'accepted conflicting CPU and GPU requests'
}

fn test_parse_sampler_stages_and_controls() ! {
	opts := parse_options(['-m', 'model.gguf', '--top-k', '7', '--min-p', '0.22', '--repeat-last-n',
		'-1', '--logit-bias', '4-0.25', '--logit-bias', '4+0.5', '--samplers', 'min-p;top-k;temperature',
		'--seed', '13'])!
	assert opts.sampling.top_k == 7
	assert opts.sampling.min_p == f32(0.22)
	assert opts.sampling.repeat_last_n == -1
	assert opts.sampling.logit_bias[4] == f32(0.25)
	assert opts.sampling.seed? == 13
	stages := opts.sampling.order?
	assert stages[0] == .min_p && stages[1] == .top_k && stages[2] == .temperature
}

fn test_model_budgets_in_mib() ! {
	defaults := parse_options(['-m', 'model.gguf'])!
	assert defaults.engine.max_model_bytes == u64(12) * 1024 * 1024 * 1024
	opts := parse_options(['-m', 'model.gguf', '--model-budget-mib', '16384', '--host-weight-budget-mib',
		'512', '--gpu-budget-mib', '8192', '--cache-budget-mib', '32'])!
	assert opts.engine.max_model_bytes == u64(16384) * 1024 * 1024
	assert opts.engine.max_decoded_weight_bytes == u64(512) * 1024 * 1024
	assert opts.engine.max_gpu_weight_bytes == u64(8192) * 1024 * 1024
	assert opts.engine.max_cache_bytes == u64(32) * 1024 * 1024
}

fn test_answer_output_stops_a_repeated_phrase() {
	mut output := AnswerOutput{}
	mut actual := ''
	parts := ['何か', 'お手伝い', 'できます', 'か？\n']
	for repeat in 0 .. 3 {
		for id, part in parts {
			visible, stopped := output.push(id, part)
			actual += visible
			assert stopped == (repeat == 2 && id == parts.len - 1)
		}
	}
	assert actual == parts.join('')
	assert output.tail() == ''
}

fn test_answer_output_preserves_a_short_repeat_at_eos() {
	mut output := AnswerOutput{}
	mut actual := ''
	for _ in 0 .. 2 {
		for id, part in ['this ', 'phrase ', 'is ', 'intentional\n'] {
			visible, stopped := output.push(id, part)
			assert !stopped
			actual += visible
		}
	}
	assert actual + output.tail() == 'this phrase is intentional\nthis phrase is intentional\n'
}

fn test_answer_output_resumes_streaming_after_a_shared_prefix() {
	mut output := AnswerOutput{}
	mut actual := ''
	for id in [0, 1, 2, 3, 0, 1, 2, 4] {
		visible, stopped := output.push(id, ['one ', 'two ', 'three ', 'four\n', 'five\n'][id])
		assert !stopped
		actual += visible
	}
	assert actual == 'one two three four\none two three five\n'
	assert output.tail() == ''
}

fn test_gpu_attention_and_expert_options() ! {
	explicit := parse_options(['-m', 'm', '--gpu-attention', '--n-gpu-layers', '3', '--gpu-experts',
		'1,3'])!
	assert explicit.engine.gpu_attention
	assert explicit.engine.gpu_experts? == [1, 3]
	auto := parse_options(['-m', 'm', '--n-gpu-layers', 'auto', '--gpu-experts', 'auto'])!
	assert auto.engine.gpu_experts?.len == 0
	assert !auto.engine.dynamic_experts
	dynamic := parse_options(['-m', 'm', '--n-gpu-layers', 'auto', '--gpu-experts', 'dynamic'])!
	assert dynamic.engine.dynamic_experts && dynamic.engine.gpu_experts == none
	assert prepare_prompt('hello', 'qwen35moe', true)!.contains('<think>')
	for item in ['1,1', '-1', '0,', '256', '1a', '', ',3'] {
		parse_options(['-m', 'm', '--n-gpu-layers', 'auto', '--gpu-experts', item]) or { continue }
		assert false, 'accepted invalid expert list'
	}
	for flags in [['--gpu-attention'], ['--gpu-experts', '1'], ['--gpu-experts', 'dynamic'],
		['--n-gpu-layers', 'auto', '--gpu-experts', 'dynamic', '--cpu-moe'],
		['--n-gpu-layers', '1', '--gpu-experts', '1', '--gpu-experts', 'dynamic'],
		['--n-gpu-layers', '0', '--gpu-attention'],
		['--n-gpu-layers', '1', '--gpu-experts', 'auto', '--cpu-moe']] {
		mut args := ['-m', 'm']
		args << flags
		parse_options(args) or { continue }
		assert false, 'accepted conflicting placement options'
	}
}

fn test_gpu_cache_storage_flags() ! {
	for i, name in ['f32', 'f16', 'q8_0'] {
		opts := parse_options(['-m', 'm', '--gpu-kv-type', name, '--n-gpu-layers', 'auto',
			'--gpu-attention'])!
		assert int(opts.engine.gpu_kv_type?) == i
	}
	opts := parse_options(['-m', 'm', '--n-gpu-layers', '1', '--gpu-attention'])!
	assert opts.engine.gpu_kv_type == none
	for flags in [['--gpu-kv-type', 'f16'], ['--gpu-attention', '--gpu-kv-type', 'int4'],
		['--gpu-attention', '--gpu-kv-type', 'f16', '--gpu-kv-type', 'f32']] {
		mut args := ['-m', 'm', '--n-gpu-layers', 'auto']
		args << flags
		parse_options(args) or { continue }
		assert false, 'invalid GPU KV options accepted'
	}
}

fn test_host_kv_options() ! {
	for i, name in ['f32', 'f16', 'q8_0'] {
		opts := parse_options(['-m', 'm', '--host-kv-type', name])!
		assert int(opts.engine.host_kv_type) == i
		assert opts.engine.gpu_kv_type == none
	}
	hybrid := parse_options(['-m', 'm', '--gpu-attention', '--n-gpu-layers', 'auto', '--host-kv-type',
		'f16'])!
	assert hybrid.engine.host_kv_type == .fp16
	alias := parse_options(['-m', 'm', '-ngl', '2', '--host-kv-type', 'q8_0', '--gpu-attention'])!
	assert alias.engine.n_gpu_layers? == 2
	assert alias.engine.host_kv_type == .q8_0
	for flags in [['--host-kv-type', 'q4_0'], ['--host-kv-type', 'f32', '--host-kv-type', 'f16'],
		['--host-kv-type', 'q8_0', '--gpu-kv-type', 'f16', '--gpu-attention', '--n-gpu-layers',
			'1']] {
		mut args := ['-m', 'm']
		args << flags
		parse_options(args) or { continue }
		assert false, 'invalid host KV options accepted'
	}
}
