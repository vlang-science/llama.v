module engine

import dl

// CUDA Driver API on 64-bit hosts. Device addresses are 64-bit integers,
// while contexts, modules, functions and streams are opaque host handles.
type CuInit = fn (u32) int
type CuDeviceGet = fn (&int, int) int
type CuDeviceGetName = fn (&char, int, int) int
type CuCtxCreate = fn (&voidptr, u32, int) int
type CuCtxDestroy = fn (voidptr) int
type CuCtxPush = fn (voidptr) int
type CuCtxPop = fn (&voidptr) int
type CuModuleLoadData = fn (&voidptr, voidptr) int
type CuModuleGetFunction = fn (&voidptr, voidptr, &char) int
type CuMemAlloc = fn (&u64, uint) int
type CuMemGetInfo = fn (&u64, &u64) int
type CuMemFree = fn (u64) int
type CuMemcpyHtoD = fn (u64, voidptr, uint) int
type CuMemcpyDtoH = fn (voidptr, u64, uint) int
type CuLaunchKernel = fn (voidptr, u32, u32, u32, u32, u32, u32, u32, voidptr, &voidptr, &voidptr) int
type CuGetErrorName = fn (int, &voidptr) int

struct CudaApi {
	library             voidptr
	init                CuInit              @[required]
	device_get          CuDeviceGet         @[required]
	device_name         CuDeviceGetName     @[required]
	context_create      CuCtxCreate         @[required]
	context_destroy     CuCtxDestroy        @[required]
	context_push        CuCtxPush           @[required]
	context_pop         CuCtxPop            @[required]
	module_load         CuModuleLoadData    @[required]
	module_get_function CuModuleGetFunction @[required]
	mem_alloc           CuMemAlloc          @[required]
	mem_get_info        CuMemGetInfo        @[required]
	mem_free            CuMemFree           @[required]
	copy_to_device      CuMemcpyHtoD        @[required]
	copy_to_host        CuMemcpyDtoH        @[required]
	launch              CuLaunchKernel      @[required]
	error_name          CuGetErrorName      @[required]
}

fn load_cuda_api() !CudaApi {
	if sizeof(voidptr) != 8 {
		return error('the CUDA backend requires a 64-bit host')
	}
	mut library := voidptr(0)
	$if windows {
		library = open_gpu_system_library('nvcuda.dll')
	} $else $if linux {
		library = dl.open('libcuda.so.1', dl.rtld_now | dl.rtld_local)
	} $else {
		return error('the CUDA backend requires 64-bit Windows or Linux')
	}
	if isnil(library) {
		return error('NVIDIA CUDA driver unavailable; install a driver for a CUDA-capable GPU')
	}
	api := bind_cuda_api(library) or {
		dl.close(library)
		return err
	}
	return api
}

fn cuda_symbol(library voidptr, name string) !voidptr {
	return dl.sym_opt(library, name) or { error('NVIDIA CUDA driver is missing ${name}') }
}

fn bind_cuda_api(library voidptr) !CudaApi {
	return CudaApi{
		library:             library
		init:                CuInit(cuda_symbol(library, 'cuInit')!)
		device_get:          CuDeviceGet(cuda_symbol(library, 'cuDeviceGet')!)
		device_name:         CuDeviceGetName(cuda_symbol(library, 'cuDeviceGetName')!)
		context_create:      CuCtxCreate(cuda_symbol(library, 'cuCtxCreate_v2')!)
		context_destroy:     CuCtxDestroy(cuda_symbol(library, 'cuCtxDestroy_v2')!)
		context_push:        CuCtxPush(cuda_symbol(library, 'cuCtxPushCurrent_v2')!)
		context_pop:         CuCtxPop(cuda_symbol(library, 'cuCtxPopCurrent_v2')!)
		module_load:         CuModuleLoadData(cuda_symbol(library, 'cuModuleLoadData')!)
		module_get_function: CuModuleGetFunction(cuda_symbol(library, 'cuModuleGetFunction')!)
		mem_alloc:           CuMemAlloc(cuda_symbol(library, 'cuMemAlloc_v2')!)
		mem_get_info:        CuMemGetInfo(cuda_symbol(library, 'cuMemGetInfo_v2')!)
		mem_free:            CuMemFree(cuda_symbol(library, 'cuMemFree_v2')!)
		copy_to_device:      CuMemcpyHtoD(cuda_symbol(library, 'cuMemcpyHtoD_v2')!)
		copy_to_host:        CuMemcpyDtoH(cuda_symbol(library, 'cuMemcpyDtoH_v2')!)
		launch:              CuLaunchKernel(cuda_symbol(library, 'cuLaunchKernel')!)
		error_name:          CuGetErrorName(cuda_symbol(library, 'cuGetErrorName')!)
	}
}

fn (api &CudaApi) check(status int, action string) ! {
	if status != 0 {
		mut name := voidptr(0)
		if api.error_name(status, &name) == 0 && !isnil(name) {
			return error('CUDA ${action}: ${unsafe { cstring_to_vstring(&char(name)) }}')
		}
		return error('CUDA ${action} failed with status ${status}')
	}
}
