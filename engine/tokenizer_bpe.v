module engine

import encoding.utf8
import strconv
import strings

enum BpePreTokenizer {
	smollm
	gpt2
	qwen2
	qwen35
	llama3
	gemma4
	bloom
	chatglm4
}

struct BpeVocabulary {
	pre           BpePreTokenizer
	ranks         map[string]int
	alphabet      []string
	bytes         map[rune]u8
	special       map[u8][]int
	ignore_merges bool
}

fn new_bpe_tokenizer(g &Gguf, tokens []string, types []i32, algorithm string) !Tokenizer {
	pre_name := if algorithm == 'gemma4' {
		'gemma4'
	} else {
		g.value[string]('tokenizer.ggml.pre')!
	}
	pre := match pre_name {
		'smollm', 'codeshell', 'exaone', 'starcoder' { BpePreTokenizer.smollm }
		'gpt-2', 'olmo', 'phi-2' { BpePreTokenizer.gpt2 }
		'qwen2', 'deepseek-r1-qwen' { BpePreTokenizer.qwen2 }
		'qwen35' { BpePreTokenizer.qwen35 }
		'llama3', 'llama-v3', 'llama-bpe', 'lfm2' { BpePreTokenizer.llama3 }
		'gemma4' { BpePreTokenizer.gemma4 }
		'bloom' { BpePreTokenizer.bloom }
		'chatglm-bpe', 'glm4', 'glm5' { BpePreTokenizer.chatglm4 }
		else { return error('unsupported GPT-2 BPE pre-tokenizer: ${pre_name}') }
	}
	if g.optional[bool]('tokenizer.ggml.add_space_prefix', false)! {
		return error('unsupported GPT-2 BPE space prefix setting')
	}
	add_bos := g.optional[bool]('tokenizer.ggml.add_bos_token', pre == .llama3)! || pre == .gemma4
	bos := if add_bos {
		g.value[u32]('tokenizer.ggml.bos_token_id')!
	} else {
		g.optional[u32]('tokenizer.ggml.bos_token_id', 0)!
	}
	eos := g.value[u32]('tokenizer.ggml.eos_token_id')!
	if bos >= u32(tokens.len) || eos >= u32(tokens.len) {
		return error('invalid GGUF special token ID')
	}

	mut vocab := map[string]int{}
	mut special := map[u8][]int{}
	end_tokens := end_token_ids(g, tokens, int(eos))!
	mut token_types := types.clone()
	mut fallback := []int{len: if pre == .gemma4 { 256 } else { 0 }, init: -1}
	for id, token in tokens {
		if token == '' {
			continue
		}
		if pre == .gemma4 {
			if token == '</s>' && id !in end_tokens {
				token_types[id] = 1
			} else if id in end_tokens && token in turn_end_markers && types[id] != 4 {
				token_types[id] = 3
			}
			if token.len == 6 && token.starts_with('<0x') && token.ends_with('>') {
				byte := strconv.parse_uint(token[3..5], 16, 8)!
				fallback[byte] = id
			}
		}
		if pre == .gemma4 || types[id] in [i32(1), 4] {
			vocab[token] = id
		}
		if token_types[id] in [i32(2), 3, 4] {
			special[token[0]] << id
		}
	}

	// GPT-2 byte-level BPE keeps printable Latin-1 bytes and assigns the
	// remaining bytes consecutive code points starting at U+0100.
	mut alphabet := []string{len: 256}
	mut bytes := map[rune]u8{}
	mut extra := 256
	for byte in 0 .. 256 {
		mut symbol := rune(byte)
		printable := (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174
		if !printable {
			symbol = rune(extra)
			extra++
		}
		alphabet[byte] = symbol.str()
		bytes[symbol] = u8(byte)
	}

	merges := g.value[[]string]('tokenizer.ggml.merges')!
	mut ranks := map[string]int{}
	for rank, pair in merges {
		separator := pair.index(' ') or { return error('invalid BPE merge at rank ${rank}') }
		if separator == 0 || separator == pair.len - 1 || pair in ranks
			|| (pre != .gemma4 && (pair[..separator] + pair[separator + 1..]) !in vocab) {
			return error('invalid BPE merge at rank ${rank}')
		}
		ranks[pair] = rank
	}

	return Tokenizer{
		tokens:     tokens
		types:      token_types
		vocab:      vocab
		bytes:      fallback
		bos:        int(bos)
		eos:        int(eos)
		infill_end: infill_end_token(g, tokens, int(eos))!
		end_tokens: end_tokens
		add_bos:    add_bos
		add_eos:    g.optional[bool]('tokenizer.ggml.add_eos_token', false)!
		bpe:        BpeVocabulary{
			pre:           pre
			ranks:         ranks
			alphabet:      alphabet
			bytes:         bytes
			special:       special
			ignore_merges: pre == .llama3 || pre_name in ['glm4', 'glm5']
		}
	}
}

fn (bpe &BpeVocabulary) decode(token string) string {
	if bpe.pre == .gemma4 {
		return token.replace(space_marker, ' ')
	}
	mut raw := []u8{cap: token.len}
	for character in token.runes() {
		raw << bpe.bytes[character] or { return token }
	}
	return raw.bytestr()
}

fn (t &Tokenizer) append_bpe(prompt string, bpe &BpeVocabulary, context int, parse_special bool, mut ids []int) ! {
	mut start := 0
	for i := 0; i < prompt.len; i++ {
		candidates := bpe.special[prompt[i]] or { continue }
		mut match_id := -1
		mut length := 0
		for id in candidates {
			if !parse_special && t.types[id] != 4 {
				continue
			}
			token := t.tokens[id]
			if token.len > length && token.len <= prompt.len - i && prompt[i..i + token.len] == token {
				match_id = id
				length = token.len
			}
		}
		if match_id < 0 {
			continue
		}
		t.append_bpe_text(prompt[start..i], bpe, context, mut ids)!
		ids << match_id
		if ids.len > context {
			return error('prompt exceeds the ${context}-token context')
		}
		start = i + length
		i = start - 1
	}
	t.append_bpe_text(prompt[start..], bpe, context, mut ids)!
}

fn (t &Tokenizer) append_bpe_text(text string, bpe &BpeVocabulary, context int, mut ids []int) ! {
	if bpe.pre == .gemma4 {
		t.append_gemma4_text(text, context, mut ids)!
		return
	}
	for start := 0; start < text.len; {
		end := match bpe.pre {
			.smollm, .gpt2 { gpt2_chunk_end(text, start, bpe.pre == .smollm) }
			.qwen2 { qwen2_chunk_end(text, start) }
			.qwen35 { bpe_chunk_end(text, start, true, 1) }
			.llama3, .chatglm4 { bpe_chunk_end(text, start, false, 3) }
			.bloom { bloom_chunk_end(text, start) }
			.gemma4 { return error('Gemma 4 BPE requires raw UTF-8') }
		}
		mut word := strings.new_builder(2 * (end - start))
		for pos in start .. end {
			word.write_string(bpe.alphabet[text[pos]])
		}
		encoded := word.str()
		if bpe.ignore_merges {
			if id := t.vocab[encoded] {
				ids << id
				if ids.len > context {
					return error('prompt exceeds the ${context}-token context')
				}
				start = end
				continue
			}
		}
		t.append_merged(encoded, context, mut ids)!
		start = end
	}
}

fn bloom_excluded(character rune) bool {
	return utf8.is_space(character) || character in [`(`, `)`, `|`, `.`, `,`, `!`, `?`, `…`,
		`。`, `，`, `、`, `।`, `۔`, `،`]
}

fn bloom_chunk_end(text string, start int) int {
	first, width := utf8.decode_rune_at(text, start)
	mut end := start + width
	next, next_width := utf8.decode_rune_at(text, end)
	starts_word := !bloom_excluded(first) || (first == ` ` && next_width > 0
		&& !bloom_excluded(next))
	for end < text.len {
		character, size := utf8.decode_rune_at(text, end)
		if bloom_excluded(character) == starts_word {
			break
		}
		if !starts_word && character == ` ` {
			following, following_size := utf8.decode_rune_at(text, end + size)
			if following_size > 0 && !bloom_excluded(following) {
				break
			}
		}
		end += size
	}
	return end
}

fn (t &Tokenizer) append_gemma4_text(text string, context int, mut ids []int) ! {
	for start := 0; start < text.len; {
		linebreaks := text[start] == `\n`
		mut end := start + 1
		for end < text.len && (text[end] == `\n`) == linebreaks {
			end++
		}
		word := text[start..end]
		if linebreaks && word in t.vocab {
			ids << t.vocab[word]
			if ids.len > context {
				return error('prompt exceeds the ${context}-token context')
			}
		} else {
			t.append_merged(word.replace(' ', space_marker), context, mut ids)!
		}
		start = end
	}
}

enum CharacterClass {
	letter
	number
	space
	other
}

fn character_class(character rune) CharacterClass {
	if utf8.is_letter(character) {
		return .letter
	}
	if utf8.is_number(character) {
		return .number
	}
	if utf8.is_space(character) {
		return .space
	}
	return .other
}

fn contraction_end(text string, start int, case_insensitive bool) int {
	end := if text.len - start >= 3 { start + 3 } else { text.len }
	prefix := text[start..end]
	piece := if case_insensitive { prefix.to_lower_ascii() } else { prefix }
	for contraction in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
		if piece.starts_with(contraction) {
			return start + contraction.len
		}
	}
	return start
}

// A single ASCII space can join a following word, number or punctuation run.
// SmolLM splits individual numbers before applying these GPT-2-style rules.
fn gpt2_chunk_end(text string, start int, split_numbers bool) int {
	first, width := utf8.decode_rune_at(text, start)
	mut end := start + width
	mut class := character_class(first)
	if split_numbers && class == .number {
		return end
	}
	if first == `'` {
		contraction := contraction_end(text, start, false)
		if contraction > start {
			return contraction
		}
	}
	if class == .space {
		mut last_space := start
		for end < text.len {
			next, size := utf8.decode_rune_at(text, end)
			class = character_class(next)
			if class != .space {
				break
			}
			last_space = end
			end += size
		}
		if end == text.len || (split_numbers && class == .number) {
			return end
		}
		// The whitespace pattern leaves the final space before non-whitespace.
		if last_space > start {
			return last_space
		}
		if first != ` ` {
			return end
		}
	}
	for end < text.len {
		next, size := utf8.decode_rune_at(text, end)
		if character_class(next) != class {
			break
		}
		end += size
	}
	return end
}

// Qwen2 allows a single prefix character before a run of letters, splits
// numbers individually, and keeps line breaks attached to punctuation or spaces.
fn qwen2_chunk_end(text string, start int) int {
	return bpe_chunk_end(text, start, false, 1)
}

fn qwen_character_class(character rune, include_marks bool) CharacterClass {
	if include_marks && is_unicode_mark(u32(character)) {
		return .letter
	}
	return character_class(character)
}

fn bpe_chunk_end(text string, start int, include_marks bool, number_limit int) int {
	first, width := utf8.decode_rune_at(text, start)
	mut end := start + width
	class := qwen_character_class(first, include_marks)
	if class == .number {
		for _ in 1 .. number_limit {
			next, size := utf8.decode_rune_at(text, end)
			if size == 0 || character_class(next) != .number {
				break
			}
			end += size
		}
		return end
	}
	if first == `'` {
		contraction := contraction_end(text, start, true)
		if contraction > start {
			return contraction
		}
	}
	next, next_width := utf8.decode_rune_at(text, end)
	next_class := qwen_character_class(next, include_marks)
	if class == .letter || (first != `\r` && first != `\n` && next_class == .letter) {
		for end < text.len {
			letter, size := utf8.decode_rune_at(text, end)
			if qwen_character_class(letter, include_marks) != .letter {
				break
			}
			end += size
		}
		return end
	}
	if class == .other || (first == ` ` && next_width > 0 && next_class == .other) {
		for end < text.len {
			symbol, size := utf8.decode_rune_at(text, end)
			if qwen_character_class(symbol, include_marks) != .other {
				break
			}
			end += size
		}
		for end < text.len && (text[end] == `\r` || text[end] == `\n`) {
			end++
		}
		return end
	}
	mut last_space := start
	mut line_end := if first == `\r` || first == `\n` { end } else { 0 }
	for end < text.len {
		space, size := utf8.decode_rune_at(text, end)
		if !utf8.is_space(space) {
			break
		}
		last_space = end
		end += size
		if space == `\r` || space == `\n` {
			line_end = end
		}
	}
	if line_end > 0 {
		return line_end
	}
	return if end < text.len && last_space > start { last_space } else { end }
}
