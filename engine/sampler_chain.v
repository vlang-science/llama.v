module engine

import math
import rand

pub enum SamplerStage {
	penalties
	top_n_sigma
	top_k
	typical
	top_p
	min_p
	xtc
	temperature
	dry
	adaptive_p
	infill
}

const sampler_order = [SamplerStage.penalties, .dry, .top_n_sigma, .top_k, .typical, .top_p, .min_p,
	.xtc, .temperature]

@[params]
pub struct SamplerOptions {
pub mut:
	seed              ?u32
	order             ?[]SamplerStage
	top_k             int
	top_p             f32 = 1
	min_p             f32
	typical_p         f32 = 1
	top_n_sigma       f32
	temperature       f32
	dynamic_range     f32
	dynamic_exponent  f32 = 1
	xtc_probability   f32
	xtc_threshold     f32 = 0.1
	min_keep          int
	repeat_last_n     int = 64
	repeat_penalty    f32 = 1
	frequency_penalty f32
	presence_penalty  f32
	logit_bias        map[int]f32
	mirostat          int
	mirostat_tau      f32 = 5
	mirostat_eta      f32 = 0.1
	dry               DryOptions
	adaptive_target   f32               = -1
	adaptive_decay    f32               = 0.9
	infill_vocab      &InfillVocabulary = unsafe { nil }
}

pub struct SampleCandidate {
pub:
	id int
pub mut:
	logit       f32
	probability f32
}

@[heap; noinit]
pub struct Sampler {
	options             SamplerOptions
	stages              []SamplerStage
	seed                u32
	dry_breakers        map[int][][]int
	dry_single_breakers map[int]bool
	pure_greedy         bool
mut:
	candidates            []SampleCandidate
	has_sample            bool
	sorted                bool
	greedy_lazy           bool
	greedy_best           int
	greedy_logits         []f32
	history               []int
	oldest                int
	counts                map[int]int
	draw                  SamplerRng
	xtc_draw              SamplerRng
	reject_draw           SamplerRng
	mirostat_mu           f32
	dry_history           []int
	dry_oldest            int
	adaptive_weighted_sum f32
	adaptive_total_weight f32
	adaptive_original     f32
	adaptive_pending      int
}

// new_sampler creates a CPU sampler with independent distribution and XTC RNG state.
pub fn new_sampler(options SamplerOptions) !&Sampler {
	for label, value in {
		'top-p':           options.top_p
		'min-p':           options.min_p
		'typical':         options.typical_p
		'XTC probability': options.xtc_probability
		'XTC threshold':   options.xtc_threshold
	} {
		if !finite_logit(value) || value < 0 || value > 1 {
			return error('${label} must be between 0 and 1')
		}
	}
	for value in [options.temperature, options.dynamic_range, options.dynamic_exponent,
		options.top_n_sigma, options.repeat_penalty, options.frequency_penalty,
		options.presence_penalty] {
		if !finite_logit(value) {
			return error('sampler parameters must be finite')
		}
	}
	if options.dynamic_range < 0 || options.dynamic_exponent <= 0
		|| !finite_logit(options.temperature + options.dynamic_range) {
		return error('invalid dynamic temperature range or exponent')
	}
	if options.repeat_penalty <= 0 || options.repeat_last_n < 0 || options.min_keep < 0 {
		return error('invalid sampler penalty or candidate count')
	}
	cfg := options.dry
	if !finite_logit(cfg.multiplier) || !finite_logit(cfg.base) || cfg.base < 1
		|| cfg.allowed_length < 0 || cfg.last_n < 0 {
		return error('invalid DRY penalty multiplier, base, or history length')
	}
	if !finite_logit(options.adaptive_target) || options.adaptive_target > 1
		|| !finite_logit(options.adaptive_decay) {
		return error('invalid adaptive-p target probability or decay')
	}
	if options.mirostat !in [0, 1, 2] || !finite_logit(2 * options.mirostat_tau)
		|| !finite_logit(options.mirostat_eta) || options.mirostat_tau < 0
		|| options.mirostat_eta < 0 {
		return error('invalid Mirostat version, target surprise, or learning rate')
	}
	for id, bias in options.logit_bias {
		if id < 0 || math.is_nan(bias) || math.is_inf(bias, 1) {
			return error('invalid logit bias for token ${id}')
		}
	}
	order := options.order or {
		if options.mirostat == 0 { sampler_order } else { [SamplerStage.temperature] }
	}
	mut stages := []SamplerStage{cap: order.len}
	for stage in order {
		if stage in stages {
			return error('sampler stage ${stage} is listed twice')
		}
		stages << stage
	}
	if .infill in stages && isnil(options.infill_vocab) {
		return error('infill requires the model vocabulary')
	}
	adaptive_slot := stages.index(.adaptive_p)
	if adaptive_slot >= 0 {
		stages.delete(adaptive_slot)
		if options.mirostat == 0 {
			stages << .adaptive_p
		}
	}
	seed := options.seed or { rand.u32() }
	mut dry_breakers := map[int][][]int{}
	mut dry_single_breakers := map[int]bool{}
	if cfg.enabled() && .dry in stages {
		for sequence in cfg.breakers {
			if sequence.len == 0 {
				continue
			}
			head := sequence[0]
			dry_breakers[head] << sequence[1..].clone()
			if sequence.len == 1 {
				dry_single_breakers[head] = true
			}
		}
	}
	pure_greedy := options.temperature == 0 && options.dynamic_range == 0 && options.mirostat == 0
		&& options.logit_bias.len == 0 && options.top_n_sigma <= 0 && options.top_k <= 0
		&& options.top_p >= 1 && options.min_p <= 0 && options.typical_p >= 1
		&& options.xtc_probability <= 0 && !cfg.enabled()
		&& !(options.repeat_last_n > 0 && (options.repeat_penalty != 1
			|| options.frequency_penalty != 0 || options.presence_penalty != 0))
		&& .infill !in stages && .adaptive_p !in stages && stages.len > 0
		&& stages[stages.len - 1] == .temperature
	mut sampler := &Sampler{
		options:             SamplerOptions{
			...options
			logit_bias:     options.logit_bias.clone()
			adaptive_decay: f32(math.clamp(options.adaptive_decay, 0, 0.99))
		}
		stages:              stages
		seed:                seed
		dry_breakers:        dry_breakers
		dry_single_breakers: dry_single_breakers
		pure_greedy:         pure_greedy
	}
	sampler.reset()
	return sampler
}

fn finite_logit(value f32) bool {
	return !math.is_nan(value) && !math.is_inf(value, 0)
}

// reset rewinds the RNGs and clears accepted token history.
pub fn (mut sampler Sampler) reset() {
	sampler.has_sample = false
	sampler.greedy_lazy = false
	sampler.greedy_logits = []f32{}
	sampler.candidates.clear()
	sampler.history.clear()
	sampler.dry_history.clear()
	sampler.dry_oldest = 0
	sampler.counts.clear()
	sampler.oldest = 0
	sampler.mirostat_mu = 2 * sampler.options.mirostat_tau
	sampler.reset_adaptive()
	sampler.draw.seed(sampler.seed)
	sampler.xtc_draw.seed(sampler.seed)
	sampler.reject_draw.seed(sampler.seed ^ u32(0x9e3779b9))
}

fn (sampler &Sampler) penalties_enabled() bool {
	cfg := sampler.options
	return cfg.repeat_last_n > 0 && (cfg.repeat_penalty != 1 || cfg.frequency_penalty != 0
		|| cfg.presence_penalty != 0)
}

// accept adds a prompt or generated token to the history used for penalties.
pub fn (mut sampler Sampler) accept(token int) {
	sampler.accept_adaptive(token)
	if sampler.options.dry.enabled() && .dry in sampler.stages {
		sampler.accept_dry(token)
	}
	if !sampler.penalties_enabled() || .penalties !in sampler.stages {
		return
	}
	if sampler.history.len == sampler.options.repeat_last_n {
		old := sampler.history[sampler.oldest]
		sampler.counts[old]--
		if sampler.counts[old] == 0 {
			sampler.counts.delete(old)
		}
		sampler.history[sampler.oldest] = token
		sampler.oldest = (sampler.oldest + 1) % sampler.history.len
	} else {
		sampler.history << token
	}
	sampler.counts[token]++
}

// candidates returns a copy of the last selection's normalized candidates.
pub fn (sampler &Sampler) candidates() []SampleCandidate {
	if !sampler.has_sample {
		return []
	}
	if sampler.greedy_lazy {
		mut out := []SampleCandidate{len: sampler.greedy_logits.len}
		for i, logit in sampler.greedy_logits {
			out[i] = SampleCandidate{
				id:          i
				logit:       logit
				probability: if i == sampler.greedy_best { f32(1) } else { f32(0) }
			}
		}
		return out
	}
	return sampler.candidates.clone()
}

@[direct_array_access]
fn sample_greedy_fast(logits []f32) !int {
	mut best := 0
	mut best_logit := logits[0]
	if math.is_nan(best_logit) || math.is_inf(best_logit, 1) {
		return error('inference produced non-finite logits')
	}
	for i := 1; i < logits.len; i++ {
		v := logits[i]
		if v > best_logit {
			if math.is_inf(v, 1) {
				return error('inference produced non-finite logits')
			}
			best_logit = v
			best = i
		} else if v != v {
			return error('inference produced non-finite logits')
		}
	}
	if !finite_logit(best_logit) {
		return error('sampler has no unmasked candidates')
	}
	return best
}

// sample applies the configured stages and selects a token. Call accept for tokens
// that enter the sequence, including any tokens supplied by a caller or constraint.
pub fn (mut sampler Sampler) sample(logits []f32) !int {
	sampler.has_sample = false
	sampler.greedy_lazy = false
	sampler.adaptive_pending = -1
	if logits.len == 0 {
		sampler.candidates.clear()
		return error('cannot sample an empty vocabulary')
	}
	if sampler.pure_greedy {
		best := sample_greedy_fast(logits)!
		sampler.greedy_best = best
		sampler.greedy_logits = logits
		sampler.greedy_lazy = true
		sampler.has_sample = true
		return best
	}
	sampler.candidates.clear()
	sampler.sorted = false
	for id, logit in logits {
		if math.is_nan(logit) || math.is_inf(logit, 1) {
			return error('inference produced non-finite logits')
		}
		sampler.candidates << SampleCandidate{ id: id, logit: logit }
	}
	for id, bias in sampler.options.logit_bias {
		if id >= logits.len {
			return error('logit bias token ${id} is outside the vocabulary')
		}
		sampler.candidates[id].logit += bias
	}
	// All reductions compare finite candidates or an explicit -infinity mask.
	sampler.best_candidate()!
	for i, stage in sampler.stages {
		match stage {
			.penalties {
				if sampler.counts.len > 0 {
					sampler.apply_penalties()
					sampler.best_candidate()!
				}
			}
			.dry {
				if sampler.dry_history.len > 0 {
					sampler.apply_dry()
					sampler.best_candidate()!
				}
			}
			.top_n_sigma { sampler.apply_top_n_sigma() }
			.top_k { sampler.apply_top_k() }
			.typical { sampler.apply_typical()! }
			.top_p { sampler.apply_top_p()! }
			.min_p { sampler.apply_min_p()! }
			.xtc { sampler.apply_xtc()! }
			.infill { sampler.apply_infill()! }
			.temperature {
				if sampler.options.temperature == 0 && sampler.options.dynamic_range == 0
					&& sampler.options.mirostat == 0 && i == sampler.stages.len - 1 {
					id := sampler.select_greedy()!
					sampler.has_sample = true
					return id
				}
				sampler.apply_temperature()!
			}
			.adaptive_p {
				id := sampler.select_adaptive()!
				sampler.has_sample = true
				return id
			}
		}
	}
	id := if sampler.options.mirostat == 0 {
		sampler.select_distribution()!
	} else {
		sampler.select_mirostat(logits.len)!
	}
	sampler.has_sample = true
	return id
}

fn (sampler &Sampler) best_candidate() !int {
	mut best := 0
	for i, item in sampler.candidates {
		if math.is_nan(item.logit) || math.is_inf(item.logit, 1) {
			return error('sampler produced non-finite logits')
		}
		if item.logit > sampler.candidates[best].logit {
			best = i
		}
	}
	if !finite_logit(sampler.candidates[best].logit) {
		return error('sampler has no unmasked candidates')
	}
	return best
}

fn (mut sampler Sampler) select_greedy() !int {
	best := sampler.best_candidate()!
	for i, mut item in sampler.candidates {
		item.probability = if i == best { 1 } else { 0 }
	}
	return sampler.candidates[best].id
}

fn (mut sampler Sampler) select_distribution() !int {
	best := sampler.best_candidate()!
	maximum := sampler.candidates[best].logit
	mut total := f64(0)
	for mut item in sampler.candidates {
		item.probability = probability_weight(item.logit - maximum)
		total += item.probability
	}
	target := sampler.draw.uniform_f64() * total
	mut cumulative := f64(0)
	mut selected := -1
	for mut item in sampler.candidates {
		cumulative += item.probability
		if selected == -1 && item.probability > 0 && cumulative >= target {
			selected = item.id
		}
		item.probability = f32(f64(item.probability) / total)
	}
	return if selected >= 0 { selected } else { sampler.candidates[best].id }
}

@[inline]
fn probability_weight(logit f32) f32 {
	return f32(math.exp(f64(logit)))
}
