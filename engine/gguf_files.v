module engine

import os

fn split_suffix(index int, count int) string {
	return '-${index + 1:05d}-of-${count:05d}.gguf'
}

fn close_mappings(mut mappings []ModelMapping) {
	for mut mapping in mappings {
		mapping.close()
	}
	mappings.clear()
}

fn read_model_files(path string, max_bytes u64) !(Gguf, []ModelMapping) {
	return read_model_files_with_options(path, max_bytes, MapOptions{})
}

fn read_model_files_with_options(path string, max_bytes u64, opts MapOptions) !(Gguf, []ModelMapping) {
	if !os.is_file(path) {
		return error('model file not found: ${path}')
	}
	first := map_model_with_options(path, max_bytes, opts)!
	mut mappings := [first]
	mut loaded := false
	defer {
		if !loaded {
			close_mappings(mut mappings)
		}
	}
	mut model := read_gguf_region(first.data, first.size)!
	count := int(model.optional[u16]('split.count', 0)!)
	if count > 1 {
		if model.value[u16]('split.no')! != 0 || !path.ends_with(split_suffix(0, count)) {
			return error('open the first GGUF shard with the suffix ${split_suffix(0, count)}')
		}
		total := model.value[i32]('split.tensors.count')!
		if total < count - 1 || total < model.tensors.len {
			return error('invalid GGUF split tensor count: ${total}')
		}
		prefix := path[..path.len - split_suffix(0, count).len]
		mut remaining := max_bytes - first.size
		for index in 1 .. count {
			shard_path := prefix + split_suffix(index, count)
			if !os.is_file(shard_path) {
				return error('missing GGUF shard: ${shard_path}')
			}
			shard := map_model_with_options(shard_path, remaining, opts)!
			mappings << shard
			remaining -= shard.size
			part := read_gguf_region(shard.data, shard.size)!
			if part.value[u16]('split.no')! != u16(index)
				|| part.value[u16]('split.count')! != u16(count)
				|| part.optional[i32]('split.tensors.count', total)! != total {
				return error('inconsistent GGUF split metadata: ${shard_path}')
			}
			if part.tensors.len == 0 || part.tensors.len > total - model.tensors.len {
				return error('invalid GGUF split tensor count: ${shard_path}')
			}
			for name, info in part.tensors {
				if name in model.tensors {
					return error('duplicate GGUF tensor across shards: ${name}')
				}
				model.tensors[name] = info
			}
		}
		if model.tensors.len != total {
			return error('GGUF split contains ${model.tensors.len} tensors, expected ${total}')
		}
	}
	if model.tensors.len == 0 {
		return error('GGUF model has no tensors')
	}
	loaded = true
	return model, mappings
}
