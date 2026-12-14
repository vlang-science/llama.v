module main

import engine

const chat_assistant = '<|im_start|>assistant\n'
const thinking_open = '<think>\n'
const thinking_end = '</think>'
const thinking_token_limit = 96
const answer_repeat_min_tokens = 4
const answer_repeat_max_tokens = 32

struct AnswerPiece {
	id   int
	text string
}

struct AnswerOutput {
mut:
	history []int
	pending []AnswerPiece
}

// Keep streaming while holding back tokens that may be copying a recent block.
// Stop after two full copies of an already displayed block.
fn (mut output AnswerOutput) push(id int, piece string) (string, bool) {
	if piece == '' {
		return '', false
	}
	output.pending << AnswerPiece{ id: id, text: piece }
	mut ready := ''
	for output.pending.len > 0 {
		mut repeating := false
		// A token that starts inside a UTF-8 character cannot be a cut point.
		if output.pending[0].text[0] & 0xc0 != 0x80 {
			for period in answer_repeat_min_tokens .. output.history.len + 1 {
				if output.matches_repeat(period) {
					if output.pending.len >= 2 * period {
						output.pending.clear()
						return ready, true
					}
					repeating = true
				}
			}
		}
		if repeating {
			break
		}
		first := output.pending[0]
		ready += first.text
		output.pending.delete(0)
		if output.history.len == answer_repeat_max_tokens {
			output.history.delete(0)
		}
		output.history << first.id
	}
	return ready, false
}

fn (output &AnswerOutput) matches_repeat(period int) bool {
	start := output.history.len - period
	for i, piece in output.pending {
		if piece.id != output.history[start + i % period] {
			return false
		}
	}
	return true
}

fn (output &AnswerOutput) tail() string {
	return output.pending.map(it.text).join('')
}

fn prepare_prompt(prompt string, architecture string, thinking bool) !string {
	if architecture !in ['qwen3', 'qwen3moe', 'qwen35', 'qwen35moe'] {
		if thinking {
			return error('--thinking and --until-answer require a Qwen3-family model')
		}
		return prompt
	}
	// Bash preserves the backslash in $'\<think>'. Repair it at the assistant boundary.
	escaped := chat_assistant + '\\' + thinking_open
	text := if prompt.ends_with(escaped) {
		prompt[..prompt.len - escaped.len] + chat_assistant + thinking_open
	} else {
		prompt
	}
	if !thinking || text.ends_with(chat_assistant + thinking_open) {
		return text
	}
	if text.ends_with(chat_assistant) {
		return text + thinking_open
	}
	if text.starts_with('<|im_start|>') {
		return error('end the ChatML prompt with an open assistant thinking block')
	}
	if text.trim_space() == '' {
		return error('provide a question with --prompt')
	}
	return '<|im_start|>user\n${text}<|im_end|>\n' + chat_assistant + thinking_open
}

fn thinking_closure(mut model engine.Model, steps int) ![]int {
	ids := model.tokenize('\n${thinking_end}\n\n', 32, add_bos: false)!
	mut has_end := false
	for id in ids {
		has_end = has_end || model.token_label(id) == thinking_end
	}
	if !has_end {
		return error('the model tokenizer does not have a </think> token')
	}
	if steps <= ids.len {
		return error('leave room for an answer by increasing --ctx-size or --n-predict')
	}
	return ids
}
