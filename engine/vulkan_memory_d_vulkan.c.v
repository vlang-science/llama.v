module engine

import vsl.vulkan

#include <vulkan/vulkan.h>

@[typedef]
struct C.VkExtensionProperties {
	extensionName [256]char
}

@[typedef]
struct C.VkPhysicalDeviceMemoryBudgetPropertiesEXT {
	sType      u32
	heapBudget [16]u64
	heapUsage  [16]u64
}

@[typedef]
struct C.VkPhysicalDeviceMemoryProperties2 {
	sType            u32
	pNext            voidptr
	memoryProperties C.VkPhysicalDeviceMemoryProperties
}

fn C.vkEnumerateDeviceExtensionProperties(vulkan.VkPhysicalDevice, &char, &u32, &C.VkExtensionProperties) vulkan.Result
fn C.vkGetInstanceProcAddr(vulkan.VkInstance, &char) voidptr

type GetMemoryProperties2 = fn (vulkan.VkPhysicalDevice, &C.VkPhysicalDeviceMemoryProperties2)

// Match VSL's storage buffer usage and memoryTypeBits without allocating memory.
fn vulkan_storage_types(device &vulkan.Device) !u32 {
	info := C.VkBufferCreateInfo{
		sType: vulkan.structure_type_buffer_create_info
		size:  vulkan.DeviceSize(sizeof(f32))
		usage: vulkan.buffer_usage_storage_buffer_bit
	}
	mut buffer := vulkan.VkBuffer(unsafe { nil })
	status := C.vkCreateBuffer(device.device, &info, unsafe { nil }, &buffer)
	if status != vulkan.result_success {
		return error('Vulkan storage memory query failed: ${status}')
	}
	defer { C.vkDestroyBuffer(device.device, buffer, unsafe { nil }) }
	mut requirements := C.VkMemoryRequirements{}
	C.vkGetBufferMemoryRequirements(device.device, buffer, &requirements)
	return requirements.memoryTypeBits
}

fn has_vulkan_budget(gpu vulkan.VkPhysicalDevice) bool {
	mut count := u32(0)
	if C.vkEnumerateDeviceExtensionProperties(gpu, unsafe { nil }, &count, unsafe { nil }) != vulkan.result_success || count == 0 {
		return false
	}
	mut extensions := []C.VkExtensionProperties{len: int(count)}
	if C.vkEnumerateDeviceExtensionProperties(gpu, unsafe { nil }, &count, extensions.data) != vulkan.result_success {
		return false
	}
	for extension in extensions {
		if unsafe { cstring_to_vstring(&extension.extensionName[0]) } == 'VK_EXT_memory_budget' {
			return true
		}
	}
	return false
}

// VSL's Vulkan 1.0 instance does not enable VK_KHR_get_physical_device_properties2.
// Use a short-lived 1.1 instance for the budget query only. Never assume the
// device order or choose between indistinguishable cards.
fn vulkan_budget(selected vulkan.VkPhysicalDevice, heap u32) ?u64 {
	mut target := C.VkPhysicalDeviceProperties{}
	C.vkGetPhysicalDeviceProperties(selected, &target)
	if !has_vulkan_budget(selected) {
		return none
	}
	app := C.VkApplicationInfo{
		sType:      vulkan.structure_type_application_info
		apiVersion: u32(C.VK_API_VERSION_1_1)
	}
	info := C.VkInstanceCreateInfo{
		sType:            vulkan.structure_type_instance_create_info
		pApplicationInfo: &app
	}
	mut instance := vulkan.VkInstance(unsafe { nil })
	if C.vkCreateInstance(&info, unsafe { nil }, &instance) != vulkan.result_success {
		return none
	}
	defer { C.vkDestroyInstance(instance, unsafe { nil }) }
	symbol := C.vkGetInstanceProcAddr(instance, c'vkGetPhysicalDeviceMemoryProperties2')
	if isnil(symbol) {
		return none
	}
	gpu := matching_vulkan_device(instance, &target)?
	mut budget := C.VkPhysicalDeviceMemoryBudgetPropertiesEXT{
		sType: u32(C.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT)
	}
	mut props := C.VkPhysicalDeviceMemoryProperties2{
		sType: u32(C.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2)
		pNext: &budget
	}
	query := unsafe { GetMemoryProperties2(symbol) }
	query(gpu, &props)
	if heap >= props.memoryProperties.memoryHeapCount {
		return none
	}
	limit := budget.heapBudget[heap]
	used := budget.heapUsage[heap]
	return if used >= limit { u64(0) } else { limit - used }
}

fn matching_vulkan_device(instance vulkan.VkInstance, target &C.VkPhysicalDeviceProperties) ?vulkan.VkPhysicalDevice {
	mut count := u32(0)
	if C.vkEnumeratePhysicalDevices(instance, &count, unsafe { nil }) != vulkan.result_success || count == 0 {
		return none
	}
	mut devices := []vulkan.VkPhysicalDevice{len: int(count), init: vulkan.VkPhysicalDevice(unsafe { nil })}
	if C.vkEnumeratePhysicalDevices(instance, &count, devices.data) != vulkan.result_success {
		return none
	}
	mut matched := vulkan.VkPhysicalDevice(unsafe { nil })
	for gpu in devices[..int(count)] {
		mut props := C.VkPhysicalDeviceProperties{}
		C.vkGetPhysicalDeviceProperties(gpu, &props)
		if props.apiVersion >= u32(C.VK_API_VERSION_1_1) && props.vendorID == target.vendorID && props.deviceID == target.deviceID
			&& props.deviceName == target.deviceName {
			if !isnil(matched) {
				return none
			}
			matched = gpu
		}
	}
	if isnil(matched) {
		return none
	}
	return matched
}
