module engine

import datatypes
import math
import strconv

const space_marker = '▁'

struct Tokenizer {
	tokens       []string
	scores       []f32
	types        []i32
	vocab        map[string]int
	bytes        []int
	bos          int
	eos          int
	infill_end   int = -1
	end_tokens   map[int]bool
	add_bos      bool
	add_eos      bool
	space_prefix bool
	space_first  bool
	spm_special  []int
	spm_rstrip   bool
	bpe          ?BpeVocabulary
}

fn new_tokenizer(g &Gguf) !Tokenizer {
	algorithm := g.value[string]('tokenizer.ggml.model')!
	if algorithm !in ['llama', 'gpt2', 'gemma4'] {
		return error('unsupported GGUF tokenizer: ${algorithm}')
	}
	if g.optional[bool]('tokenizer.ggml.remove_extra_whitespaces', false)! {
		return error('unsupported tokenizer whitespace setting')
	}
	tokens := g.value[[]string]('tokenizer.ggml.tokens')!
	types := g.value[[]i32]('tokenizer.ggml.token_type')!
	if tokens.len == 0 || types.len != tokens.len {
		return error('GGUF tokenizer arrays have inconsistent lengths')
	}
	if algorithm != 'llama' {
		return new_bpe_tokenizer(g, tokens, types, algorithm)
	}
	scores := g.value[[]f32]('tokenizer.ggml.scores')!
	if scores.len != tokens.len {
		return error('GGUF tokenizer arrays have inconsistent lengths')
	}
	bos := g.optional[u32]('tokenizer.ggml.bos_token_id', 1)!
	eos := g.optional[u32]('tokenizer.ggml.eos_token_id', 2)!
	unknown := g.optional[u32]('tokenizer.ggml.unknown_token_id', 0)!
	if bos >= u32(tokens.len) || eos >= u32(tokens.len) || unknown >= u32(tokens.len) {
		return error('invalid GGUF special token ID')
	}
	end_tokens := end_token_ids(g, tokens, int(eos))!
	mut spm_types := types.clone()
	mut vocab := map[string]int{}
	mut bytes := []int{len: 256, init: int(unknown)}
	mut special := []int{}
	for i, token in tokens {
		if i in end_tokens && token in turn_end_markers {
			// The reference treats recognized turn markers as control tokens,
			// including Gemma 3's user-defined </s> piece.
			spm_types[i] = 3
		}
		match spm_types[i] {
			1 { // Normal vocabulary piece
				if math.is_nan(scores[i]) {
					return error('invalid SentencePiece token at ID ${i}')
				}
				if token != '' {
					vocab[token] = i
				}
			}
			2, 3, 4 {
				if token != '' {
					special << i
				}
			}
			6 { // Byte fallback
				if token.len != 6 || !token.starts_with('<0x') || !token.ends_with('>') {
					return error('invalid SentencePiece byte token: ${token}')
				}
				value := strconv.parse_uint(token[3..5], 16, 8)!
				bytes[int(value)] = i
			}
			else {}
		}
	}
	special.sort_with_compare(fn [tokens] (a &int, b &int) int {
		return tokens[*b].len - tokens[*a].len
	})
	model_name := g.optional[string]('general.name', '')!.to_lower()
	return Tokenizer{
		tokens:       tokens
		scores:       scores
		types:        spm_types
		vocab:        vocab
		bytes:        bytes
		bos:          int(bos)
		eos:          int(eos)
		infill_end:   infill_end_token(g, tokens, int(eos))!
		end_tokens:   end_tokens
		add_bos:      g.optional[bool]('tokenizer.ggml.add_bos_token', true)!
		add_eos:      g.optional[bool]('tokenizer.ggml.add_eos_token', false)!
		space_prefix: g.optional[bool]('tokenizer.ggml.add_space_prefix', true)!
		space_first:  g.optional[string]('tokenizer.ggml.metaspace.prepend_scheme', '')! == 'first'
		spm_special:  special
		spm_rstrip:   model_name.contains('phi-3') || model_name.contains('phi3')
	}
}

struct Merge {
	left     int
	right    int
	end      int
	priority f32
}

// The heap pops the highest priority first and the leftmost pair on ties.
fn (a Merge) < (b Merge) bool {
	return a.priority > b.priority || (a.priority == b.priority && a.left < b.left)
}

struct Symbol {
	start int
mut:
	end  int
	prev int
	next int
}

fn (t &Tokenizer) queue_merge(text string, symbols []Symbol, left int, mut queue datatypes.MinHeap[Merge]) {
	if left < 0 {
		return
	}
	right := symbols[left].next
	if right < 0 {
		return
	}
	end := symbols[right].end
	start := symbols[left].start
	priority := if bpe := t.bpe {
		middle := symbols[right].start
		rank := bpe.ranks[text[start..middle] + ' ' + text[middle..end]] or { return }
		-f32(rank)
	} else {
		id := t.vocab[text[start..end]] or { return }
		t.scores[id]
	}
	queue.insert(Merge{ left: left, right: right, end: end, priority: priority })
}

fn (t &Tokenizer) encode(prompt string, context int) ![]int {
	return t.encode_prompt(prompt, context, TokenizeOptions{})
}

fn (t &Tokenizer) encode_prompt(prompt string, context int, options TokenizeOptions) ![]int {
	mut ids := t.encode_with_bos(prompt, context, options.add_bos)!
	if options.add_eos && t.add_eos {
		if ids.len >= context {
			return error('prompt exceeds the ${context}-token context')
		}
		ids << t.eos
	}
	return ids
}

fn (t &Tokenizer) encode_with_bos(prompt string, context int, add_bos bool) ![]int {
	return t.encode_text(prompt, context, add_bos, true)
}

fn (t &Tokenizer) encode_text(prompt string, context int, add_bos bool, parse_special bool) ![]int {
	if context < 0 {
		return error('token limit must be non-negative')
	}
	mut ids := []int{}
	if add_bos && t.add_bos {
		if context == 0 {
			return error('prompt exceeds the 0-token context')
		}
		ids << t.bos
	}
	if bpe := t.bpe {
		t.append_bpe(prompt, &bpe, context, parse_special, mut ids)!
	} else if prompt.len > 0 {
		t.append_spm(prompt, context, parse_special, mut ids)!
	}
	return ids
}

fn (t &Tokenizer) append_merged(text string, context int, mut ids []int) ! {
	mut symbols := []Symbol{}
	for start := 0; start < text.len; {
		end := start + math.min(utf8_char_len(text[start]), text.len - start)
		symbols << Symbol{ start: start, end: end, prev: symbols.len - 1, next: symbols.len + 1 }
		start = end
	}
	symbols.last().next = -1
	mut queue := datatypes.MinHeap[Merge]{}
	for i in 0 .. symbols.len - 1 {
		t.queue_merge(text, symbols, i, mut queue)
	}
	for queue.len() > 0 {
		merge := queue.pop()!
		left, right := merge.left, merge.right
		// A neighboring merge can invalidate a queued pair.
		if symbols[left].next != right || symbols[right].end != merge.end || symbols[left].end != symbols[right].start {
			continue
		}
		next := symbols[right].next
		symbols[left].end = merge.end
		symbols[left].next = next
		symbols[right].next = -1
		symbols[right].end = -1
		if next >= 0 {
			symbols[next].prev = left
		}
		t.queue_merge(text, symbols, symbols[left].prev, mut queue)
		t.queue_merge(text, symbols, left, mut queue)
	}
	for i := 0; i >= 0; i = symbols[i].next {
		symbol := symbols[i]
		piece := text[symbol.start..symbol.end]
		// SmolLM skips byte symbols that are absent from its vocabulary.
		if id := t.vocab[piece] {
			ids << id
		} else if t.bytes.len > 0 {
			for j in symbol.start .. symbol.end {
				byte_id := t.bytes[text[j]]
				if byte_id >= 0 {
					ids << byte_id
				}
			}
		}
		if ids.len > context {
			return error('prompt exceeds the ${context}-token context')
		}
	}
}

fn (t &Tokenizer) is_end(id int) bool {
	return id in t.end_tokens
}

fn (t &Tokenizer) piece(id int) string {
	token := t.tokens[id]
	match t.types[id] {
		3, 5 { return '' } // Control and unused
		6 {
			value := strconv.parse_uint(token[3..5], 16, 8) or { return '�' }
			return [u8(value)].bytestr()
		}
		4 { return token }
		else {
			if bpe := t.bpe {
				return bpe.decode(token)
			}
			if !token.contains(space_marker) {
				return token
			}
			return token.replace(space_marker, ' ')
		}
	}
}
