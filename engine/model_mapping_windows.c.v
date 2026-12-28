module engine

#include <windows.h>

fn C.GetFileSizeEx(file voidptr, size voidptr) int
fn C.ReadFile(file voidptr, buf voidptr, to_read u32, read &u32, overlapped voidptr) int
fn C.VirtualLock(addr voidptr, size uint) int
fn C.VirtualUnlock(addr voidptr, size uint) int

struct MapOptions {
	no_mmap bool
	mlock   bool
}

struct ModelMapping {
	data    &u8 = unsafe { nil }
	size    u64
	is_mmap bool
	locked  bool
}

fn map_model(path string, remaining u64) !ModelMapping {
	return map_model_with_options(path, remaining, MapOptions{})
}

fn map_model_with_options(path string, remaining u64, opts MapOptions) !ModelMapping {
	file := C.CreateFileW(path.to_wide(), C.GENERIC_READ, C.FILE_SHARE_READ, unsafe { nil },
		C.OPEN_EXISTING, C.FILE_ATTRIBUTE_NORMAL | C.FILE_FLAG_SEQUENTIAL_SCAN, unsafe { nil })
	if file == voidptr(-1) {
		return error('could not open GGUF file ${path}')
	}
	defer { C.CloseHandle(file) }
	mut file_size := i64(0)
	if C.GetFileSizeEx(file, voidptr(&file_size)) == 0 || file_size <= 0
		|| u64(uint(file_size)) != u64(file_size) {
		return error('invalid GGUF file size: ${path}')
	}
	size := u64(file_size)
	if size > remaining {
		return error('GGUF file exceeds the remaining model budget of ${remaining} bytes: ${path}')
	}
	if opts.no_mmap {
		buf := unsafe { C.malloc(uint(size)) }
		if isnil(buf) {
			return error('could not allocate ${size} bytes for GGUF file ${path}')
		}
		mut offset := u64(0)
		for offset < size {
			chunk := if size - offset > u64(1 << 24) { u32(1 << 24) } else { u32(size - offset) }
			mut got := u32(0)
			if C.ReadFile(file, unsafe { &u8(buf) + offset }, chunk, &got, unsafe { nil }) == 0
				|| got == 0 {
				unsafe { C.free(buf) }
				return error('could not read GGUF file ${path}')
			}
			offset += u64(got)
		}
		mut locked := false
		if opts.mlock {
			locked = C.VirtualLock(buf, uint(size)) != 0
		}
		return ModelMapping{
			data:    unsafe { &u8(buf) }
			size:    size
			is_mmap: false
			locked:  locked
		}
	}
	mapping := C.CreateFileMappingW(file, unsafe { nil }, C.PAGE_READONLY, 0, 0, unsafe { nil })
	if isnil(mapping) {
		return error('could not create mapping for GGUF file ${path}')
	}
	defer { C.CloseHandle(mapping) }
	addr := C.MapViewOfFile(mapping, C.FILE_MAP_READ, 0, 0, uint(size))
	if isnil(addr) {
		return error('could not map GGUF file ${path}')
	}
	mut locked := false
	if opts.mlock {
		locked = C.VirtualLock(addr, uint(size)) != 0
	}
	return ModelMapping{
		data:    unsafe { &u8(addr) }
		size:    size
		is_mmap: true
		locked:  locked
	}
}

fn (mut m ModelMapping) close() {
	if isnil(m.data) {
		return
	}
	if m.locked {
		C.VirtualUnlock(m.data, uint(m.size))
	}
	if m.is_mmap {
		C.UnmapViewOfFile(m.data)
	} else {
		unsafe { C.free(m.data) }
	}
}
