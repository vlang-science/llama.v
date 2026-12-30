module engine

import os

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

fn C.lseek(fd int, offset i64, whence int) i64
fn C.read(fd int, buf voidptr, count uint) int
fn C.posix_madvise(addr voidptr, len uint, advice int) int
fn C.mlock(addr voidptr, len uint) int
fn C.munlock(addr voidptr, len uint) int

$if linux {
	fn C.posix_fadvise(fd int, offset i64, len i64, advice int) int
}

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
	mut file := os.open(path)!
	defer { file.close() }
	file_size := i64(C.lseek(file.fd, 0, C.SEEK_END))
	if file_size <= 0 || u64(uint(file_size)) != u64(file_size) {
		return error('invalid GGUF file size: ${path}')
	}
	size := u64(file_size)
	if size > remaining {
		return error('GGUF file exceeds the remaining model budget of ${remaining} bytes: ${path}')
	}
	$if linux {
		C.posix_fadvise(file.fd, 0, 0, C.POSIX_FADV_SEQUENTIAL)
	}
	if opts.no_mmap {
		if C.lseek(file.fd, 0, C.SEEK_SET) < 0 {
			return error('could not seek GGUF file ${path}')
		}
		buf := unsafe { C.malloc(uint(size)) }
		if isnil(buf) {
			return error('could not allocate ${size} bytes for GGUF file ${path}')
		}
		mut offset := u64(0)
		for offset < size {
			chunk := if size - offset > u64(1 << 24) { uint(1 << 24) } else { uint(size - offset) }
			n := C.read(file.fd, unsafe { &u8(buf) + offset }, chunk)
			if n <= 0 {
				unsafe { C.free(buf) }
				return error('could not read GGUF file ${path}')
			}
			offset += u64(n)
		}
		mut locked := false
		if opts.mlock {
			locked = C.mlock(buf, uint(size)) == 0
		}
		return ModelMapping{
			data:    unsafe { &u8(buf) }
			size:    size
			is_mmap: false
			locked:  locked
		}
	}
	addr := unsafe { C.mmap(nil, uint(size), C.PROT_READ, C.MAP_SHARED, file.fd, 0) }
	if addr == voidptr(C.MAP_FAILED) {
		return error('could not map GGUF file ${path}')
	}
	C.posix_madvise(addr, uint(size), C.POSIX_MADV_WILLNEED)
	mut locked := false
	if opts.mlock {
		locked = C.mlock(addr, uint(size)) == 0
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
		C.munlock(m.data, uint(m.size))
	}
	if m.is_mmap {
		unsafe { C.munmap(m.data, uint(m.size)) }
	} else {
		unsafe { C.free(m.data) }
	}
}
