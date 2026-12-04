//go:build wayland && vulkan

package main

/*
#cgo pkg-config: vulkan wayland-client
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_wayland.h>
#include <string.h>

static VkResult makeWaylandSurface(VkInstance instance, void *display, void *surface, VkSurfaceKHR *out) {
	VkWaylandSurfaceCreateInfoKHR info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR;
	info.display = display;
	info.surface = surface;
	return vkCreateWaylandSurfaceKHR(instance, &info, NULL, out);
}

static int waylandPresent(VkPhysicalDevice device, uint32_t family, void *display) {
	return vkGetPhysicalDeviceWaylandPresentationSupportKHR(device, family, display) == VK_TRUE;
}
*/
import "C"
import (
	"fmt"
	"unsafe"

	"github.com/go-gl/glfw/v3.3/glfw"
	vk "github.com/vulkan-go/vulkan"
)

func waylandDisplay(window *glfw.Window) unsafe.Pointer {
	dpy := glfw.GetWaylandDisplay()
	if dpy == nil {
		fatal("GLFW did not connect to a Wayland display")
	}
	return unsafe.Pointer(dpy)
}

func createSurface(instance vk.Instance, window *glfw.Window) vk.Surface {
	dpy := waylandDisplay(window)
	wlSurface := window.GetWaylandWindow()
	if wlSurface == nil {
		fatal("GLFW did not create a Wayland surface")
	}
	var surface C.VkSurfaceKHR
	inst := *(*C.VkInstance)(unsafe.Pointer(&instance))
	res := C.makeWaylandSurface(inst, dpy, unsafe.Pointer(wlSurface), &surface)
	if res != C.VK_SUCCESS {
		fatal(fmt.Sprintf("vkCreateWaylandSurfaceKHR failed (%d)", int(res)))
	}
	return *(*vk.Surface)(unsafe.Pointer(&surface))
}

func waylandQueuePresents(device vk.PhysicalDevice, family uint32, display unsafe.Pointer) bool {
	phys := *(*C.VkPhysicalDevice)(unsafe.Pointer(&device))
	return C.waylandPresent(phys, C.uint32_t(family), display) != 0
}
