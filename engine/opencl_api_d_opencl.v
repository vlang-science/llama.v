module engine

import dl

// PoCL initializes LLVM, whose fatal signal handlers include SIGXCPU.
// Select Boehm's real-time restart signal at GC_INIT, before OpenCL loads.
// Leave the suspend signal and the process CPU time limit unchanged.
$if linux && gcboehm ?&& !no_gc_threads ? {
	#flag -DGC_SIG_THR_RESTART=SIGRTMIN+5
}

const cl_device_not_found = i32(-1)
const cl_invalid_value = i32(-30)
const cl_platform_not_found = i32(-1001)
const cl_device_cpu = u64(1 << 1)
const cl_device_gpu = u64(1 << 2)
const cl_device_accelerator = u64(1 << 3)
const cl_device_all = u64(0xffffffff)
const cl_device_type = u32(0x1000)
const cl_device_max_alloc_size = u32(0x1010)
const cl_device_global_mem_size = u32(0x101f)
const cl_device_endian_little = u32(0x1026)
const cl_device_available = u32(0x1027)
const cl_device_name = u32(0x102b)
const cl_context_platform = uint(0x1084)
const cl_program_build_log = u32(0x1183)
const cl_kernel_work_group_size = u32(0x11b0)
const cl_mem_write_only = u64(1 << 1)
const cl_mem_read_write = u64(1)
const cl_mem_read_only = u64(1 << 2)
const cl_mem_copy_host_ptr = u64(1 << 5)
const cl_blocking = u32(1)

// OpenCL cl_int stays 32-bit on hosts where the V int is pointer-sized.
type ClGetPlatforms = fn (u32, &voidptr, &u32) i32
type ClGetDevices = fn (voidptr, u64, u32, &voidptr, &u32) i32
type ClGetDeviceInfo = fn (voidptr, u32, uint, voidptr, &uint) i32
type ClCreateContext = fn (voidptr, u32, &voidptr, voidptr, voidptr, &i32) voidptr
type ClCreateQueue = fn (voidptr, voidptr, u64, &i32) voidptr
type ClCreateProgram = fn (voidptr, u32, &&char, &uint, &i32) voidptr
type ClBuildProgram = fn (voidptr, u32, &voidptr, &char, voidptr, voidptr) i32
type ClGetProgramBuildInfo = fn (voidptr, voidptr, u32, uint, voidptr, &uint) i32
type ClCreateKernel = fn (voidptr, &char, &i32) voidptr
type ClGetKernelWorkGroupInfo = fn (voidptr, voidptr, u32, uint, voidptr, &uint) i32
type ClCreateBuffer = fn (voidptr, u64, uint, voidptr, &i32) voidptr
type ClEnqueueBuffer = fn (voidptr, voidptr, u32, uint, uint, voidptr, u32, &voidptr, &voidptr) i32
type ClSetKernelArg = fn (voidptr, u32, uint, voidptr) i32
type ClEnqueueKernel = fn (voidptr, voidptr, u32, &uint, &uint, &uint, u32, &voidptr, &voidptr) i32
type ClFinish = fn (voidptr) i32
type ClRelease = fn (voidptr) i32

struct OpenClApi {
	library                voidptr
	get_platforms          ClGetPlatforms           @[required]
	get_devices            ClGetDevices             @[required]
	get_device_info        ClGetDeviceInfo          @[required]
	create_context         ClCreateContext          @[required]
	create_queue           ClCreateQueue            @[required]
	create_program         ClCreateProgram          @[required]
	build_program          ClBuildProgram           @[required]
	get_program_build_info ClGetProgramBuildInfo    @[required]
	create_kernel          ClCreateKernel           @[required]
	get_kernel_group_info  ClGetKernelWorkGroupInfo @[required]
	create_buffer          ClCreateBuffer           @[required]
	write_buffer           ClEnqueueBuffer          @[required]
	read_buffer            ClEnqueueBuffer          @[required]
	set_kernel_arg         ClSetKernelArg           @[required]
	enqueue_kernel         ClEnqueueKernel          @[required]
	finish                 ClFinish                 @[required]
	release_buffer         ClRelease                @[required]
	release_kernel         ClRelease                @[required]
	release_program        ClRelease                @[required]
	release_queue          ClRelease                @[required]
	release_context        ClRelease                @[required]
}

struct OpenClDevice {
	platform voidptr
	device   voidptr
}

fn load_opencl_api() !OpenClApi {
	// OpenCL's Windows entry points use the uniform 64-bit calling convention.
	if sizeof(voidptr) != 8 {
		return error('the OpenCL backend requires a 64-bit host')
	}
	library := $if macos {
		dl.open('/System/Library/Frameworks/OpenCL.framework/OpenCL', dl.rtld_now | dl.rtld_local)
	} $else $if windows {
		open_gpu_system_library('OpenCL.dll')
	} $else $if linux {
		dl.open('libOpenCL.so.1', dl.rtld_now | dl.rtld_local)
	} $else {
		return error('the OpenCL backend requires 64-bit macOS, Linux, or Windows')
	}
	if isnil(library) {
		return error('OpenCL runtime unavailable')
	}
	api := bind_opencl_api(library) or {
		dl.close(library)
		return err
	}
	return api
}

fn opencl_symbol(library voidptr, name string) !voidptr {
	return dl.sym_opt(library, name) or { error('OpenCL runtime is missing ${name}') }
}

fn bind_opencl_api(library voidptr) !OpenClApi {
	return OpenClApi{
		library:                library
		get_platforms:          ClGetPlatforms(opencl_symbol(library, 'clGetPlatformIDs')!)
		get_devices:            ClGetDevices(opencl_symbol(library, 'clGetDeviceIDs')!)
		get_device_info:        ClGetDeviceInfo(opencl_symbol(library, 'clGetDeviceInfo')!)
		create_context:         ClCreateContext(opencl_symbol(library, 'clCreateContext')!)
		create_queue:           ClCreateQueue(opencl_symbol(library, 'clCreateCommandQueue')!)
		create_program:         ClCreateProgram(opencl_symbol(library, 'clCreateProgramWithSource')!)
		build_program:          ClBuildProgram(opencl_symbol(library, 'clBuildProgram')!)
		get_program_build_info: ClGetProgramBuildInfo(opencl_symbol(library, 'clGetProgramBuildInfo')!)
		create_kernel:          ClCreateKernel(opencl_symbol(library, 'clCreateKernel')!)
		get_kernel_group_info:  ClGetKernelWorkGroupInfo(opencl_symbol(library, 'clGetKernelWorkGroupInfo')!)
		create_buffer:          ClCreateBuffer(opencl_symbol(library, 'clCreateBuffer')!)
		write_buffer:           ClEnqueueBuffer(opencl_symbol(library, 'clEnqueueWriteBuffer')!)
		read_buffer:            ClEnqueueBuffer(opencl_symbol(library, 'clEnqueueReadBuffer')!)
		set_kernel_arg:         ClSetKernelArg(opencl_symbol(library, 'clSetKernelArg')!)
		enqueue_kernel:         ClEnqueueKernel(opencl_symbol(library, 'clEnqueueNDRangeKernel')!)
		finish:                 ClFinish(opencl_symbol(library, 'clFinish')!)
		release_buffer:         ClRelease(opencl_symbol(library, 'clReleaseMemObject')!)
		release_kernel:         ClRelease(opencl_symbol(library, 'clReleaseKernel')!)
		release_program:        ClRelease(opencl_symbol(library, 'clReleaseProgram')!)
		release_queue:          ClRelease(opencl_symbol(library, 'clReleaseCommandQueue')!)
		release_context:        ClRelease(opencl_symbol(library, 'clReleaseContext')!)
	}
}

fn check_opencl(status i32, operation string) ! {
	if status != 0 {
		return error('OpenCL ${operation} failed (status ${status})')
	}
}

fn (api &OpenClApi) select_device(require_gpu bool) !(voidptr, voidptr, u64) {
	mut count := u32(0)
	status := api.get_platforms(0, unsafe { nil }, &count)
	if status == cl_platform_not_found {
		return error('OpenCL platform unavailable')
	}
	check_opencl(status, 'query platform count')!
	if count == 0 || count > u32(max_int) {
		return error('OpenCL platform unavailable')
	}
	mut platforms := []voidptr{len: int(count), init: voidptr(0)}
	check_opencl(api.get_platforms(count, &platforms[0], unsafe { nil }), 'enumerate platforms')!
	mut candidates := map[u64]OpenClDevice{}
	for platform in platforms {
		for device in api.platform_devices(platform)! {
			mut available := u32(0)
			check_opencl(api.get_device_info(device, cl_device_available, sizeof(u32), &available,
				unsafe { nil }), 'read device availability')!
			if available == 0 {
				continue
			}
			mut flags := u64(0)
			check_opencl(api.get_device_info(device, cl_device_type, sizeof(u64), &flags,
				unsafe { nil }), 'read device type')!
			if flags & cl_device_gpu != 0 {
				return platform, device, cl_device_gpu
			}
			for kind in [cl_device_accelerator, cl_device_cpu] {
				if flags & kind != 0 && kind !in candidates {
					candidates[kind] = OpenClDevice{platform, device}
				}
			}
		}
	}
	if !require_gpu {
		for kind in [cl_device_accelerator, cl_device_cpu] {
			if candidate := candidates[kind] {
				return candidate.platform, candidate.device, kind
			}
		}
	}
	return error(if require_gpu {
		'OpenCL GPU device unavailable'
	} else {
		'OpenCL device unavailable'
	})
}

fn (api &OpenClApi) platform_devices(platform voidptr) ![]voidptr {
	mut count := u32(0)
	mut status := api.get_devices(platform, cl_device_all, 0, unsafe { nil }, &count)
	if no_opencl_devices(status, count) {
		return []voidptr{}
	}
	check_opencl(status, 'query device count')!
	if count == 0 {
		return []voidptr{}
	}
	if count > u32(max_int) {
		return error('invalid OpenCL device count')
	}
	mut devices := []voidptr{len: int(count), init: voidptr(0)}
	mut found := u32(0)
	status = api.get_devices(platform, cl_device_all, count, &devices[0], &found)
	if no_opencl_devices(status, found) {
		return []voidptr{}
	}
	check_opencl(status, 'enumerate devices')!
	return if found < count { devices[..int(found)] } else { devices }
}

fn no_opencl_devices(status i32, count u32) bool {
	$if macos {
		// The system runtime may return CL_INVALID_VALUE on a virtual host with no OpenCL device.
		if status == cl_invalid_value && count == 0 {
			return true
		}
	}
	return status == cl_device_not_found
}

fn (api &OpenClApi) device_name(device voidptr) !string {
	mut length := uint(0)
	check_opencl(api.get_device_info(device, cl_device_name, 0, unsafe { nil }, &length),
		'query device name length')!
	if length == 0 || length > uint(max_int) {
		return error('invalid OpenCL device name length')
	}
	mut name := []u8{len: int(length)}
	check_opencl(api.get_device_info(device, cl_device_name, length, name.data, unsafe { nil }),
		'read device name')!
	return name[..name.len - 1].bytestr()
}

fn (api &OpenClApi) build_log(program voidptr, device voidptr) string {
	mut length := uint(0)
	if api.get_program_build_info(program, device, cl_program_build_log, 0, unsafe { nil },
		&length) != 0 || length <= 1 || length > uint(max_int) {
		return ''
	}
	mut message := []u8{len: int(length)}
	if api.get_program_build_info(program, device, cl_program_build_log, length, message.data,
		unsafe { nil }) != 0 {
		return ''
	}
	return message[..message.len - 1].bytestr().trim_space()
}
