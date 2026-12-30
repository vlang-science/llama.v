module server

import strings

// ChatMessage represents a single turn in an OpenAI chat completion request.
pub struct ChatMessage {
pub:
	role    string
	content string
}

// format_chat_messages renders OpenAI chat messages into a model prompt using
// the GGUF chat template hint or architecture family, preserving stable common
// prefixes across multi-turn conversations for KV prefix cache reuse.
pub fn format_chat_messages(messages []ChatMessage, chat_template string, architecture string) string {
	if messages.len == 0 {
		return ''
	}
	if chat_template.contains('<|im_start|>')
		|| architecture in ['qwen2', 'qwen3', 'qwen3moe', 'qwen35', 'qwen35moe', 'qwen3vl', 'smollm3'] {
		return format_chatml(messages)
	}
	if chat_template.contains('<|start_header_id|>') {
		return format_llama3(messages)
	}
	if chat_template.contains('<start_of_turn>')
		|| architecture in ['gemma', 'gemma2', 'gemma3', 'gemma4'] {
		return format_gemma(messages)
	}
	if chat_template.contains('[INST]') {
		return format_llama2(messages)
	}
	return format_plain_chat(messages)
}

fn format_chatml(messages []ChatMessage) string {
	mut b := strings.new_builder(256)
	for msg in messages {
		role := if msg.role != '' { msg.role } else { 'user' }
		b.write_string('<|im_start|>')
		b.write_string(role)
		b.write_string('\n')
		b.write_string(msg.content)
		b.write_string('<|im_end|>\n')
	}
	b.write_string('<|im_start|>assistant\n')
	return b.str()
}

fn format_llama3(messages []ChatMessage) string {
	mut b := strings.new_builder(256)
	for msg in messages {
		role := if msg.role != '' { msg.role } else { 'user' }
		b.write_string('<|start_header_id|>')
		b.write_string(role)
		b.write_string('<|end_header_id|>\n\n')
		b.write_string(msg.content)
		b.write_string('<|eot_id|>')
	}
	b.write_string('<|start_header_id|>assistant<|end_header_id|>\n\n')
	return b.str()
}

fn format_gemma(messages []ChatMessage) string {
	mut b := strings.new_builder(256)
	for msg in messages {
		role := match msg.role {
			'assistant' { 'model' }
			'system' { 'user' }
			else {
				if msg.role != '' { msg.role } else { 'user' }
			}
		}
		b.write_string('<start_of_turn>')
		b.write_string(role)
		b.write_string('\n')
		b.write_string(msg.content)
		b.write_string('<end_of_turn>\n')
	}
	b.write_string('<start_of_turn>model\n')
	return b.str()
}

fn format_llama2(messages []ChatMessage) string {
	mut b := strings.new_builder(256)
	mut system_prefix := ''
	for msg in messages {
		match msg.role {
			'system' {
				system_prefix = '<<SYS>>\n${msg.content}\n<</SYS>>\n\n'
			}
			'assistant' {
				b.write_string(msg.content)
				b.write_string(' ')
			}
			else {
				b.write_string('[INST] ')
				if system_prefix != '' {
					b.write_string(system_prefix)
					system_prefix = ''
				}
				b.write_string(msg.content)
				b.write_string(' [/INST] ')
			}
		}
	}
	return b.str()
}

fn format_plain_chat(messages []ChatMessage) string {
	if messages.len == 1 && messages[0].role in ['', 'user'] {
		return messages[0].content
	}
	mut b := strings.new_builder(256)
	for msg in messages {
		role := if msg.role != '' { msg.role } else { 'user' }
		b.write_string(role)
		b.write_string(': ')
		b.write_string(msg.content)
		b.write_string('\n')
	}
	b.write_string('assistant: ')
	return b.str()
}
