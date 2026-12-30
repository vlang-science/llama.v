module main

import engine
import math
import strconv

const sampler_usage = '      --top-k N, --top-p P, --min-p P, --typical P
      --top-n-sigma N, --min-keep N
      --repeat-last-n N, --repeat-penalty P, --frequency-penalty P, --presence-penalty P
      --xtc-probability P, --xtc-threshold P, --dynatemp-range N, --dynatemp-exp N
      --mirostat 0|1|2, --mirostat-tau N, --mirostat-eta N
      --dry-multiplier N, --dry-base N, --dry-allowed-length N, --dry-penalty-last-n N
      --dry-sequence-breaker TEXT   Set a DRY boundary (repeatable, none clears them)
      --adaptive-target P, --adaptive-decay N (used with adaptive-p in --samplers)
      --samplers LIST   Semicolon-delimited sampler stage order
      --logit-bias ID+N Add N to a token logit (negative values accepted)'

fn parse_sampler_order(value string) ![]engine.SamplerStage {
	mut order := []engine.SamplerStage{}
	for name in value.split(';') {
		order << match name {
			'penalties' { engine.SamplerStage.penalties }
			'dry' { engine.SamplerStage.dry }
			'adaptive-p', 'adaptive_p' { engine.SamplerStage.adaptive_p }
			'infill' { engine.SamplerStage.infill }
			'top_n_sigma', 'top-n-sigma' { engine.SamplerStage.top_n_sigma }
			'top_k', 'top-k' { engine.SamplerStage.top_k }
			'typ_p', 'typical_p', 'typical' { engine.SamplerStage.typical }
			'top_p', 'top-p' { engine.SamplerStage.top_p }
			'min_p', 'min-p' { engine.SamplerStage.min_p }
			'xtc' { engine.SamplerStage.xtc }
			'temperature', 'temp' { engine.SamplerStage.temperature }
			else { return error('unknown sampler stage ${name}') }
		}
	}
	return order
}

fn parse_sampler_option(mut opts Options, flag string, value string) ! {
	match flag {
		'--seed' {
			if value != '-1' {
				opts.sampling.seed = u32(strconv.parse_uint(value, 10, 32)!)
			}
		}
		'--top-k', '--min-keep', '--repeat-last-n', '--mirostat' {
			count := int(strconv.parse_int(value, 10, 32)!)
			match flag {
				'--top-k' { opts.sampling.top_k = count }
				'--min-keep' { opts.sampling.min_keep = count }
				'--mirostat' { opts.sampling.mirostat = count }
				else { opts.sampling.repeat_last_n = count }
			}
		}
		'--samplers' {
			opts.sampling.order = parse_sampler_order(value)!
		}
		'--dry-allowed-length' {
			opts.sampling.dry.allowed_length = int(strconv.parse_uint(value, 10, 31)!)
		}
		'--dry-penalty-last-n' {
			opts.sampling.dry.last_n = int(strconv.parse_uint(value, 10, 31)!)
		}
		'--dry-sequence-breaker' {
			mut breakers := opts.dry_breakers or { []string{} }
			if value == 'none' {
				breakers.clear()
			} else {
				breakers << value
			}
			opts.dry_breakers = breakers
		}
		'--logit-bias' {
			sign := value.index_any('+-')
			if sign <= 0 {
				return error('--logit-bias expects a token ID followed by +N or -N')
			}
			id := int(strconv.parse_uint(value[..sign], 10, 31)!)
			raw := value[sign..]
			bias := if raw == '-inf' { f32(math.inf(-1)) } else { f32(strconv.atof64(raw)!) }
			opts.sampling.logit_bias[id] += bias
		}
		else {
			number := f32(strconv.atof64(value)!)
			if math.is_nan(number) || math.is_inf(number, 0) {
				return error('${flag} must be finite')
			}
			match flag {
				'--temp' {
					if number < 0 {
						return error('--temp must be non-negative')
					}
					opts.sampling.temperature = number
				}
				'--top-p' { opts.sampling.top_p = number }
				'--min-p' { opts.sampling.min_p = number }
				'--typical', '--typical-p' { opts.sampling.typical_p = number }
				'--top-n-sigma', '--top-nsigma' { opts.sampling.top_n_sigma = number }
				'--xtc-probability' { opts.sampling.xtc_probability = number }
				'--xtc-threshold' { opts.sampling.xtc_threshold = number }
				'--dynatemp-range' { opts.sampling.dynamic_range = number }
				'--dynatemp-exp' { opts.sampling.dynamic_exponent = number }
				'--repeat-penalty' { opts.sampling.repeat_penalty = number }
				'--frequency-penalty' { opts.sampling.frequency_penalty = number }
				'--presence-penalty' { opts.sampling.presence_penalty = number }
				'--dry-multiplier' { opts.sampling.dry.multiplier = number }
				'--adaptive-target' { opts.sampling.adaptive_target = number }
				'--adaptive-decay' { opts.sampling.adaptive_decay = number }
				'--dry-base' {
					if number >= 1 {
						opts.sampling.dry.base = number
					}
				}
				'--mirostat-tau' { opts.sampling.mirostat_tau = number }
				'--mirostat-eta' { opts.sampling.mirostat_eta = number }
				else { return error('unknown sampler option ${flag}') }
			}
		}
	}
}
