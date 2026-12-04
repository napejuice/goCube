//go:build wayland && vulkan

// A colored cube tumbling and bouncing in a window, drawn with Vulkan on Wayland.
//
//	go run -tags wayland,vulkan .
package main

import (
	"embed"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"time"
	"unsafe"

	"github.com/go-gl/glfw/v3.3/glfw"
	vk "github.com/vulkan-go/vulkan"
)

//go:embed shaders/cube.vert.spv shaders/cube.frag.spv
var shaderFiles embed.FS

func init() { runtime.LockOSThread() }

func main() {
	if os.Getenv("WAYLAND_DISPLAY") == "" {
		fatal("WAYLAND_DISPLAY is not set. This program only runs in a Wayland session.")
	}
	a := &app{start: time.Now()}
	a.setupMotion()
	a.init()
	defer a.shutdown()
	fmt.Println("A window titled \"goCube\" should be on screen. The cube tumbles and bounces around the window, and its faces change color every 3 seconds.")
	fmt.Println("Up and Down change how fast it tumbles. Left makes it smaller, Right makes it bigger. Esc quits.")
	a.loop()
}

type app struct {
	start    time.Time
	window   *glfw.Window
	resized  bool
	instance vk.Instance
	surface  vk.Surface
	phys     vk.PhysicalDevice
	device   vk.Device
	queue    vk.Queue
	family   uint32
	display  unsafe.Pointer
	memFlags []vk.MemoryPropertyFlags

	swapchain    vk.Swapchain
	format       vk.Format
	extent       vk.Extent2D
	views        []vk.ImageView
	depthImage   vk.Image
	depthMem     vk.DeviceMemory
	depthView    vk.ImageView
	framebuffers []vk.Framebuffer

	renderPass vk.RenderPass
	pipeline   vk.Pipeline
	pipeLayout vk.PipelineLayout
	descLayout vk.DescriptorSetLayout
	descPool   vk.DescriptorPool
	descSet    vk.DescriptorSet
	vertBuf    vk.Buffer
	vertMem    vk.DeviceMemory
	indexBuf   vk.Buffer
	indexMem   vk.DeviceMemory
	indexCount uint32
	uniformBuf vk.Buffer
	uniformMem vk.DeviceMemory
	uniformPtr unsafe.Pointer
	rng        *rand.Rand
	orient     quat
	omega      [3]float32
	target     [3]float32
	nextSpin   time.Time
	pos        [2]float32 // center of the cube, right and up along the window
	vel        [2]float32
	spinScale  float32
	cubeScale  float32 // size drawn this frame
	sizeTarget float32 // size the arrow keys asked for
	colors     [6][4]float32
	nextColor  time.Time
	lastFrame  time.Time
	cmdPool    vk.CommandPool
	cmds       []vk.CommandBuffer
	imageReady vk.Semaphore
	drawDone   vk.Semaphore
	frameFence vk.Fence
}

func (a *app) init() {
	if err := glfw.Init(); err != nil {
		fatal(err.Error())
	}
	if !glfw.VulkanSupported() {
		fatal("Vulkan is not available to GLFW")
	}
	vk.SetGetInstanceProcAddr(glfw.GetVulkanGetInstanceProcAddress())
	if err := vk.Init(); err != nil {
		fatal(err.Error())
	}

	glfw.WindowHint(glfw.ClientAPI, glfw.NoAPI)
	glfw.WindowHint(glfw.Resizable, glfw.True)
	win, err := glfw.CreateWindow(1280, 720, "goCube", nil, nil)
	if err != nil {
		fatal(err.Error())
	}
	a.window = win
	win.SetKeyCallback(a.onKey)
	win.SetFramebufferSizeCallback(func(_ *glfw.Window, _, _ int) { a.resized = true })
	// Give the compositor a chance to hand the window a real surface.
	glfw.PollEvents()

	a.display = waylandDisplay(win)
	a.createInstance(win)
	if err := vk.InitInstance(a.instance); err != nil {
		fatal(err.Error())
	}
	a.surface = createSurface(a.instance, win)
	a.pickDevice()
	a.createDevice()
	a.createBuffers()
	a.createDescriptors()
	a.createSwapchain()
	a.createPipeline()
	a.recordCommands()
	a.createSync()
}

func (a *app) createInstance(win *glfw.Window) {
	exts := win.GetRequiredInstanceExtensions()
	if !contains(exts, "VK_KHR_wayland_surface") {
		fatal("GLFW did not request VK_KHR_wayland_surface. goCube only runs on Wayland.")
	}
	for i := range exts {
		exts[i] = cstr(exts[i])
	}
	appInfo := vk.ApplicationInfo{
		SType:              vk.StructureTypeApplicationInfo,
		PApplicationName:   cstr("goCube"),
		ApplicationVersion: vk.MakeVersion(1, 0, 0),
		PEngineName:        cstr("goCube"),
		EngineVersion:      vk.MakeVersion(1, 0, 0),
		ApiVersion:         vk.ApiVersion10,
	}
	info := vk.InstanceCreateInfo{
		SType:                   vk.StructureTypeInstanceCreateInfo,
		PApplicationInfo:        &appInfo,
		EnabledExtensionCount:   uint32(len(exts)),
		PpEnabledExtensionNames: exts,
	}
	store(&a.instance, func(p *vk.Instance) { check(vk.CreateInstance(&info, nil, p), "CreateInstance") })
}

func (a *app) pickDevice() {
	var count uint32
	check(vk.EnumeratePhysicalDevices(a.instance, &count, nil), "EnumeratePhysicalDevices")
	if count == 0 {
		fatal("no Vulkan GPU found")
	}
	devs := make([]vk.PhysicalDevice, count)
	check(vk.EnumeratePhysicalDevices(a.instance, &count, devs), "EnumeratePhysicalDevices")

	var chosen vk.PhysicalDevice
	var family uint32
	var chosenName string
	for _, dev := range devs {
		fam, ok := a.graphicsFamily(dev)
		if !ok {
			continue
		}
		var props vk.PhysicalDeviceProperties
		vk.GetPhysicalDeviceProperties(dev, &props)
		props.Deref()
		name := vk.ToString(props.DeviceName[:])
		chosen, family, chosenName = dev, fam, name
		if props.DeviceType == vk.PhysicalDeviceTypeDiscreteGpu {
			break
		}
	}
	if chosenName == "" {
		fatal("no GPU can draw this Wayland window")
	}
	a.phys = chosen
	a.family = family
	fmt.Println("GPU:", chosenName)
}

func (a *app) graphicsFamily(dev vk.PhysicalDevice) (uint32, bool) {
	var count uint32
	vk.GetPhysicalDeviceQueueFamilyProperties(dev, &count, nil)
	props := make([]vk.QueueFamilyProperties, count)
	vk.GetPhysicalDeviceQueueFamilyProperties(dev, &count, props)
	for i := range props {
		props[i].Deref()
		if props[i].QueueFlags&vk.QueueFlags(vk.QueueGraphicsBit) == 0 {
			continue
		}
		var supported vk.Bool32
		check(vk.GetPhysicalDeviceSurfaceSupport(dev, uint32(i), a.surface, &supported), "GetPhysicalDeviceSurfaceSupport")
		if supported == 0 || !waylandQueuePresents(dev, uint32(i), a.display) {
			continue
		}
		return uint32(i), true
	}
	return 0, false
}

func (a *app) createDevice() {
	var mem vk.PhysicalDeviceMemoryProperties
	vk.GetPhysicalDeviceMemoryProperties(a.phys, &mem)
	mem.Deref()
	a.memFlags = make([]vk.MemoryPropertyFlags, mem.MemoryTypeCount)
	for i := uint32(0); i < mem.MemoryTypeCount; i++ {
		mem.MemoryTypes[i].Deref()
		a.memFlags[i] = mem.MemoryTypes[i].PropertyFlags
	}

	priority := []float32{1}
	queues := []vk.DeviceQueueCreateInfo{{
		SType:            vk.StructureTypeDeviceQueueCreateInfo,
		QueueFamilyIndex: a.family,
		QueueCount:       1,
		PQueuePriorities: priority,
	}}
	exts := []string{cstr(vk.KhrSwapchainExtensionName)}
	info := vk.DeviceCreateInfo{
		SType:                   vk.StructureTypeDeviceCreateInfo,
		QueueCreateInfoCount:    1,
		PQueueCreateInfos:       queues,
		EnabledExtensionCount:   1,
		PpEnabledExtensionNames: exts,
	}
	store(&a.device, func(p *vk.Device) { check(vk.CreateDevice(a.phys, &info, nil, p), "CreateDevice") })
	store(&a.queue, func(p *vk.Queue) { vk.GetDeviceQueue(a.device, a.family, 0, p) })

	pool := vk.CommandPoolCreateInfo{
		SType:            vk.StructureTypeCommandPoolCreateInfo,
		QueueFamilyIndex: a.family,
	}
	store(&a.cmdPool, func(p *vk.CommandPool) { check(vk.CreateCommandPool(a.device, &pool, nil, p), "CreateCommandPool") })
}

func (a *app) createSwapchain() {
	var caps vk.SurfaceCapabilities
	check(vk.GetPhysicalDeviceSurfaceCapabilities(a.phys, a.surface, &caps), "GetPhysicalDeviceSurfaceCapabilities")
	caps.Deref()
	caps.CurrentExtent.Deref()
	caps.MinImageExtent.Deref()
	caps.MaxImageExtent.Deref()

	width, height := a.extentFromCaps(caps)
	if width == 0 || height == 0 {
		a.extent = vk.Extent2D{}
		return
	}
	a.extent = vk.Extent2D{Width: width, Height: height}
	a.format = a.chooseFormat()

	count := caps.MinImageCount + 1
	if caps.MaxImageCount > 0 && count > caps.MaxImageCount {
		count = caps.MaxImageCount
	}
	alpha := vk.CompositeAlphaOpaqueBit
	if caps.SupportedCompositeAlpha&vk.CompositeAlphaFlags(vk.CompositeAlphaOpaqueBit) == 0 {
		alpha = firstAlpha(caps.SupportedCompositeAlpha)
	}
	info := vk.SwapchainCreateInfo{
		SType:            vk.StructureTypeSwapchainCreateInfo,
		Surface:          a.surface,
		MinImageCount:    count,
		ImageFormat:      a.format,
		ImageColorSpace:  vk.ColorSpaceSrgbNonlinear,
		ImageExtent:      a.extent,
		ImageArrayLayers: 1,
		ImageUsage:       vk.ImageUsageFlags(vk.ImageUsageColorAttachmentBit),
		ImageSharingMode: vk.SharingModeExclusive,
		PreTransform:     caps.CurrentTransform,
		CompositeAlpha:   alpha,
		PresentMode:      vk.PresentModeFifo,
		Clipped:          vk.True,
	}
	store(&a.swapchain, func(p *vk.Swapchain) { check(vk.CreateSwapchain(a.device, &info, nil, p), "CreateSwapchain") })

	var n uint32
	check(vk.GetSwapchainImages(a.device, a.swapchain, &n, nil), "GetSwapchainImages")
	images := make([]vk.Image, n)
	check(vk.GetSwapchainImages(a.device, a.swapchain, &n, images), "GetSwapchainImages")
	a.views = make([]vk.ImageView, n)
	for i, img := range images {
		a.views[i] = a.makeView(img, a.format, vk.ImageAspectFlags(vk.ImageAspectColorBit))
	}
	a.createDepth()
	if a.renderPass == vk.NullRenderPass {
		a.createRenderPass()
	}
	a.framebuffers = make([]vk.Framebuffer, n)
	for i := range a.views {
		attachments := []vk.ImageView{a.views[i], a.depthView}
		fb := vk.FramebufferCreateInfo{
			SType:           vk.StructureTypeFramebufferCreateInfo,
			RenderPass:      a.renderPass,
			AttachmentCount: 2,
			PAttachments:    attachments,
			Width:           a.extent.Width,
			Height:          a.extent.Height,
			Layers:          1,
		}
		store(&a.framebuffers[i], func(p *vk.Framebuffer) { check(vk.CreateFramebuffer(a.device, &fb, nil, p), "CreateFramebuffer") })
	}
	a.allocateCommands(n)
}

func (a *app) extentFromCaps(caps vk.SurfaceCapabilities) (uint32, uint32) {
	if caps.CurrentExtent.Width != ^uint32(0) {
		return caps.CurrentExtent.Width, caps.CurrentExtent.Height
	}
	w, h := a.window.GetFramebufferSize()
	return clampU32(uint32(w), caps.MinImageExtent.Width, caps.MaxImageExtent.Width),
		clampU32(uint32(h), caps.MinImageExtent.Height, caps.MaxImageExtent.Height)
}

func (a *app) chooseFormat() vk.Format {
	var n uint32
	check(vk.GetPhysicalDeviceSurfaceFormats(a.phys, a.surface, &n, nil), "GetPhysicalDeviceSurfaceFormats")
	formats := make([]vk.SurfaceFormat, n)
	check(vk.GetPhysicalDeviceSurfaceFormats(a.phys, a.surface, &n, formats), "GetPhysicalDeviceSurfaceFormats")
	for i := range formats {
		formats[i].Deref()
		if formats[i].Format == vk.FormatB8g8r8a8Unorm && formats[i].ColorSpace == vk.ColorSpaceSrgbNonlinear {
			return formats[i].Format
		}
	}
	if len(formats) == 0 {
		fatal("the Wayland surface has no image formats")
	}
	formats[0].Deref()
	if formats[0].Format == vk.FormatUndefined {
		return vk.FormatB8g8r8a8Unorm
	}
	return formats[0].Format
}

func (a *app) createDepth() {
	info := vk.ImageCreateInfo{
		SType:       vk.StructureTypeImageCreateInfo,
		ImageType:   vk.ImageType2d,
		Format:      vk.FormatD32Sfloat,
		Extent:      vk.Extent3D{Width: a.extent.Width, Height: a.extent.Height, Depth: 1},
		MipLevels:   1,
		ArrayLayers: 1,
		Samples:     vk.SampleCount1Bit,
		Tiling:      vk.ImageTilingOptimal,
		Usage:       vk.ImageUsageFlags(vk.ImageUsageDepthStencilAttachmentBit),
		SharingMode: vk.SharingModeExclusive,
	}
	store(&a.depthImage, func(p *vk.Image) { check(vk.CreateImage(a.device, &info, nil, p), "CreateImage depth") })
	a.depthMem = a.bindImage(a.depthImage, vk.MemoryPropertyFlags(vk.MemoryPropertyDeviceLocalBit))
	a.depthView = a.makeView(a.depthImage, vk.FormatD32Sfloat, vk.ImageAspectFlags(vk.ImageAspectDepthBit))
}

func (a *app) makeView(image vk.Image, format vk.Format, aspect vk.ImageAspectFlags) vk.ImageView {
	info := vk.ImageViewCreateInfo{
		SType:    vk.StructureTypeImageViewCreateInfo,
		Image:    image,
		ViewType: vk.ImageViewType2d,
		Format:   format,
		Components: vk.ComponentMapping{
			R: vk.ComponentSwizzleIdentity,
			G: vk.ComponentSwizzleIdentity,
			B: vk.ComponentSwizzleIdentity,
			A: vk.ComponentSwizzleIdentity,
		},
		SubresourceRange: vk.ImageSubresourceRange{
			AspectMask: aspect,
			LevelCount: 1,
			LayerCount: 1,
		},
	}
	var view vk.ImageView
	check(vk.CreateImageView(a.device, &info, nil, &view), "CreateImageView")
	return view
}

func (a *app) createRenderPass() {
	attachments := []vk.AttachmentDescription{
		{
			Format:         a.format,
			Samples:        vk.SampleCount1Bit,
			LoadOp:         vk.AttachmentLoadOpClear,
			StoreOp:        vk.AttachmentStoreOpStore,
			StencilLoadOp:  vk.AttachmentLoadOpDontCare,
			StencilStoreOp: vk.AttachmentStoreOpDontCare,
			InitialLayout:  vk.ImageLayoutUndefined,
			FinalLayout:    vk.ImageLayoutPresentSrc,
		},
		{
			Format:         vk.FormatD32Sfloat,
			Samples:        vk.SampleCount1Bit,
			LoadOp:         vk.AttachmentLoadOpClear,
			StoreOp:        vk.AttachmentStoreOpDontCare,
			StencilLoadOp:  vk.AttachmentLoadOpDontCare,
			StencilStoreOp: vk.AttachmentStoreOpDontCare,
			InitialLayout:  vk.ImageLayoutUndefined,
			FinalLayout:    vk.ImageLayoutDepthStencilAttachmentOptimal,
		},
	}
	colorRef := []vk.AttachmentReference{{Attachment: 0, Layout: vk.ImageLayoutColorAttachmentOptimal}}
	depthRef := vk.AttachmentReference{Attachment: 1, Layout: vk.ImageLayoutDepthStencilAttachmentOptimal}
	subpass := []vk.SubpassDescription{{
		PipelineBindPoint:       vk.PipelineBindPointGraphics,
		ColorAttachmentCount:    1,
		PColorAttachments:       colorRef,
		PDepthStencilAttachment: &depthRef,
	}}
	deps := []vk.SubpassDependency{{
		SrcSubpass:    vk.SubpassExternal,
		DstSubpass:    0,
		SrcStageMask:  vk.PipelineStageFlags(vk.PipelineStageColorAttachmentOutputBit | vk.PipelineStageEarlyFragmentTestsBit),
		DstStageMask:  vk.PipelineStageFlags(vk.PipelineStageColorAttachmentOutputBit | vk.PipelineStageEarlyFragmentTestsBit),
		DstAccessMask: vk.AccessFlags(vk.AccessColorAttachmentWriteBit | vk.AccessDepthStencilAttachmentWriteBit),
	}}
	info := vk.RenderPassCreateInfo{
		SType:           vk.StructureTypeRenderPassCreateInfo,
		AttachmentCount: 2,
		PAttachments:    attachments,
		SubpassCount:    1,
		PSubpasses:      subpass,
		DependencyCount: 1,
		PDependencies:   deps,
	}
	store(&a.renderPass, func(p *vk.RenderPass) { check(vk.CreateRenderPass(a.device, &info, nil, p), "CreateRenderPass") })
}

func (a *app) createPipeline() {
	vert := loadSPIRV("shaders/cube.vert.spv")
	frag := loadSPIRV("shaders/cube.frag.spv")
	var vertMod, fragMod vk.ShaderModule
	check(vk.CreateShaderModule(a.device, &vk.ShaderModuleCreateInfo{
		SType: vk.StructureTypeShaderModuleCreateInfo, CodeSize: spirvBytes(vert), PCode: vert,
	}, nil, &vertMod), "CreateShaderModule vertex")
	check(vk.CreateShaderModule(a.device, &vk.ShaderModuleCreateInfo{
		SType: vk.StructureTypeShaderModuleCreateInfo, CodeSize: spirvBytes(frag), PCode: frag,
	}, nil, &fragMod), "CreateShaderModule fragment")
	defer vk.DestroyShaderModule(a.device, vertMod, nil)
	defer vk.DestroyShaderModule(a.device, fragMod, nil)

	stages := []vk.PipelineShaderStageCreateInfo{
		{SType: vk.StructureTypePipelineShaderStageCreateInfo, Stage: vk.ShaderStageVertexBit, Module: vertMod, PName: cstr("main")},
		{SType: vk.StructureTypePipelineShaderStageCreateInfo, Stage: vk.ShaderStageFragmentBit, Module: fragMod, PName: cstr("main")},
	}
	binding := []vk.VertexInputBindingDescription{{
		Binding: 0, Stride: uint32(unsafe.Sizeof(vertex{})), InputRate: vk.VertexInputRateVertex,
	}}
	attrs := []vk.VertexInputAttributeDescription{
		{Location: 0, Binding: 0, Format: vk.FormatR32g32b32Sfloat, Offset: 0},
		{Location: 1, Binding: 0, Format: vk.FormatR32Sfloat, Offset: 12},
	}
	vertexInput := vk.PipelineVertexInputStateCreateInfo{
		SType:                           vk.StructureTypePipelineVertexInputStateCreateInfo,
		VertexBindingDescriptionCount:   1,
		PVertexBindingDescriptions:      binding,
		VertexAttributeDescriptionCount: 2,
		PVertexAttributeDescriptions:    attrs,
	}
	assembly := vk.PipelineInputAssemblyStateCreateInfo{
		SType: vk.StructureTypePipelineInputAssemblyStateCreateInfo, Topology: vk.PrimitiveTopologyTriangleList,
	}
	viewport := vk.PipelineViewportStateCreateInfo{
		SType: vk.StructureTypePipelineViewportStateCreateInfo, ViewportCount: 1, ScissorCount: 1,
	}
	raster := vk.PipelineRasterizationStateCreateInfo{
		SType: vk.StructureTypePipelineRasterizationStateCreateInfo, PolygonMode: vk.PolygonModeFill,
		CullMode: vk.CullModeFlags(vk.CullModeBackBit), FrontFace: vk.FrontFaceCounterClockwise, LineWidth: 1,
	}
	msaa := vk.PipelineMultisampleStateCreateInfo{
		SType: vk.StructureTypePipelineMultisampleStateCreateInfo, RasterizationSamples: vk.SampleCount1Bit,
	}
	depth := vk.PipelineDepthStencilStateCreateInfo{
		SType: vk.StructureTypePipelineDepthStencilStateCreateInfo, DepthTestEnable: vk.True,
		DepthWriteEnable: vk.True, DepthCompareOp: vk.CompareOpLess,
	}
	blendAtt := []vk.PipelineColorBlendAttachmentState{{
		ColorWriteMask: vk.ColorComponentFlags(vk.ColorComponentRBit | vk.ColorComponentGBit | vk.ColorComponentBBit | vk.ColorComponentABit),
	}}
	blend := vk.PipelineColorBlendStateCreateInfo{
		SType: vk.StructureTypePipelineColorBlendStateCreateInfo, AttachmentCount: 1, PAttachments: blendAtt,
	}
	dynamics := []vk.DynamicState{vk.DynamicStateViewport, vk.DynamicStateScissor}
	dynamic := vk.PipelineDynamicStateCreateInfo{
		SType: vk.StructureTypePipelineDynamicStateCreateInfo, DynamicStateCount: 2, PDynamicStates: dynamics,
	}
	pipe := []vk.GraphicsPipelineCreateInfo{{
		SType:               vk.StructureTypeGraphicsPipelineCreateInfo,
		StageCount:          2,
		PStages:             stages,
		PVertexInputState:   &vertexInput,
		PInputAssemblyState: &assembly,
		PViewportState:      &viewport,
		PRasterizationState: &raster,
		PMultisampleState:   &msaa,
		PDepthStencilState:  &depth,
		PColorBlendState:    &blend,
		PDynamicState:       &dynamic,
		Layout:              a.pipeLayout,
		RenderPass:          a.renderPass,
	}}
	pipelines := make([]vk.Pipeline, 1)
	var cache vk.PipelineCache
	check(vk.CreateGraphicsPipelines(a.device, cache, 1, pipe, nil, pipelines), "CreateGraphicsPipelines")
	a.pipeline = pipelines[0]
}

func (a *app) createBuffers() {
	verts := cubeVertices()
	a.vertBuf, a.vertMem = a.hostBuffer(byteSlice(unsafe.Pointer(&verts[0]), len(verts)*int(unsafe.Sizeof(verts[0]))), vk.BufferUsageFlags(vk.BufferUsageVertexBufferBit))
	indices := cubeIndices()
	a.indexCount = uint32(len(indices))
	a.indexBuf, a.indexMem = a.hostBuffer(byteSlice(unsafe.Pointer(&indices[0]), len(indices)*int(unsafe.Sizeof(indices[0]))), vk.BufferUsageFlags(vk.BufferUsageIndexBufferBit))
	uniformSize := vk.DeviceSize(unsafe.Sizeof(frameUniforms{}))
	a.uniformBuf, a.uniformMem = a.createBuffer(uniformSize, vk.BufferUsageFlags(vk.BufferUsageUniformBufferBit), hostMemory)
	store(&a.uniformPtr, func(p *unsafe.Pointer) {
		check(vk.MapMemory(a.device, a.uniformMem, 0, uniformSize, 0, p), "MapMemory")
	})
}

func (a *app) createDescriptors() {
	binding := []vk.DescriptorSetLayoutBinding{{
		Binding: 0, DescriptorType: vk.DescriptorTypeUniformBuffer, DescriptorCount: 1,
		StageFlags: vk.ShaderStageFlags(vk.ShaderStageVertexBit),
	}}
	layout := vk.DescriptorSetLayoutCreateInfo{
		SType: vk.StructureTypeDescriptorSetLayoutCreateInfo, BindingCount: 1, PBindings: binding,
	}
	store(&a.descLayout, func(p *vk.DescriptorSetLayout) {
		check(vk.CreateDescriptorSetLayout(a.device, &layout, nil, p), "CreateDescriptorSetLayout")
	})
	pipeLayout := vk.PipelineLayoutCreateInfo{
		SType: vk.StructureTypePipelineLayoutCreateInfo, SetLayoutCount: 1, PSetLayouts: []vk.DescriptorSetLayout{a.descLayout},
	}
	store(&a.pipeLayout, func(p *vk.PipelineLayout) {
		check(vk.CreatePipelineLayout(a.device, &pipeLayout, nil, p), "CreatePipelineLayout")
	})

	poolSize := []vk.DescriptorPoolSize{{Type: vk.DescriptorTypeUniformBuffer, DescriptorCount: 1}}
	pool := vk.DescriptorPoolCreateInfo{
		SType: vk.StructureTypeDescriptorPoolCreateInfo, MaxSets: 1, PoolSizeCount: 1, PPoolSizes: poolSize,
	}
	store(&a.descPool, func(p *vk.DescriptorPool) {
		check(vk.CreateDescriptorPool(a.device, &pool, nil, p), "CreateDescriptorPool")
	})
	alloc := vk.DescriptorSetAllocateInfo{
		SType: vk.StructureTypeDescriptorSetAllocateInfo, DescriptorPool: a.descPool, DescriptorSetCount: 1,
		PSetLayouts: []vk.DescriptorSetLayout{a.descLayout},
	}
	store(&a.descSet, func(p *vk.DescriptorSet) {
		check(vk.AllocateDescriptorSets(a.device, &alloc, p), "AllocateDescriptorSets")
	})
	bufInfo := []vk.DescriptorBufferInfo{{Buffer: a.uniformBuf, Range: vk.DeviceSize(unsafe.Sizeof(frameUniforms{}))}}
	write := []vk.WriteDescriptorSet{{
		SType: vk.StructureTypeWriteDescriptorSet, DstSet: a.descSet, DescriptorCount: 1,
		DescriptorType: vk.DescriptorTypeUniformBuffer, PBufferInfo: bufInfo,
	}}
	vk.UpdateDescriptorSets(a.device, 1, write, 0, nil)
}

func (a *app) createSync() {
	sem := vk.SemaphoreCreateInfo{SType: vk.StructureTypeSemaphoreCreateInfo}
	store(&a.imageReady, func(p *vk.Semaphore) { check(vk.CreateSemaphore(a.device, &sem, nil, p), "CreateSemaphore") })
	store(&a.drawDone, func(p *vk.Semaphore) { check(vk.CreateSemaphore(a.device, &sem, nil, p), "CreateSemaphore") })
	fence := vk.FenceCreateInfo{SType: vk.StructureTypeFenceCreateInfo, Flags: vk.FenceCreateFlags(vk.FenceCreateSignaledBit)}
	store(&a.frameFence, func(p *vk.Fence) { check(vk.CreateFence(a.device, &fence, nil, p), "CreateFence") })
}

func (a *app) allocateCommands(n uint32) {
	if len(a.cmds) > 0 {
		vk.FreeCommandBuffers(a.device, a.cmdPool, uint32(len(a.cmds)), a.cmds)
	}
	a.cmds = make([]vk.CommandBuffer, n)
	info := vk.CommandBufferAllocateInfo{
		SType: vk.StructureTypeCommandBufferAllocateInfo, CommandPool: a.cmdPool,
		Level: vk.CommandBufferLevelPrimary, CommandBufferCount: n,
	}
	check(vk.AllocateCommandBuffers(a.device, &info, a.cmds), "AllocateCommandBuffers")
}

func (a *app) recordCommands() {
	if a.extent.Width == 0 {
		return
	}
	for i, cb := range a.cmds {
		begin := vk.CommandBufferBeginInfo{SType: vk.StructureTypeCommandBufferBeginInfo}
		check(vk.BeginCommandBuffer(cb, &begin), "BeginCommandBuffer")
		clears := []vk.ClearValue{
			vk.NewClearValue([]float32{0.05, 0.06, 0.09, 1}),
			vk.NewClearDepthStencil(1, 0),
		}
		vk.CmdBeginRenderPass(cb, &vk.RenderPassBeginInfo{
			SType: vk.StructureTypeRenderPassBeginInfo, RenderPass: a.renderPass, Framebuffer: a.framebuffers[i],
			RenderArea: vk.Rect2D{Extent: a.extent}, ClearValueCount: 2, PClearValues: clears,
		}, vk.SubpassContentsInline)
		vk.CmdBindPipeline(cb, vk.PipelineBindPointGraphics, a.pipeline)
		vk.CmdSetViewport(cb, 0, 1, []vk.Viewport{{
			Width: float32(a.extent.Width), Height: float32(a.extent.Height), MaxDepth: 1,
		}})
		vk.CmdSetScissor(cb, 0, 1, []vk.Rect2D{{Extent: a.extent}})
		vk.CmdBindVertexBuffers(cb, 0, 1, []vk.Buffer{a.vertBuf}, []vk.DeviceSize{0})
		vk.CmdBindIndexBuffer(cb, a.indexBuf, 0, vk.IndexTypeUint16)
		vk.CmdBindDescriptorSets(cb, vk.PipelineBindPointGraphics, a.pipeLayout, 0, 1, []vk.DescriptorSet{a.descSet}, 0, nil)
		vk.CmdDrawIndexed(cb, a.indexCount, 1, 0, 0, 0)
		vk.CmdEndRenderPass(cb)
		check(vk.EndCommandBuffer(cb), "EndCommandBuffer")
	}
}

func (a *app) loop() {
	for !a.window.ShouldClose() {
		glfw.PollEvents()
		a.draw()
	}
}

func (a *app) draw() {
	if a.resized || a.extent.Width == 0 {
		a.recreateSwapchain()
		a.resized = false
		if a.extent.Width == 0 {
			glfw.WaitEvents()
			return
		}
	}
	check(vk.WaitForFences(a.device, 1, []vk.Fence{a.frameFence}, vk.True, vk.MaxUint64), "WaitForFences")
	var index uint32
	res := vk.AcquireNextImage(a.device, a.swapchain, vk.MaxUint64, a.imageReady, vk.NullFence, &index)
	if res == vk.ErrorOutOfDate {
		a.recreateSwapchain()
		return
	}
	if res != vk.Success && res != vk.Suboptimal {
		check(res, "AcquireNextImage")
	}
	a.writeFrame()
	check(vk.ResetFences(a.device, 1, []vk.Fence{a.frameFence}), "ResetFences")
	waitStage := []vk.PipelineStageFlags{vk.PipelineStageFlags(vk.PipelineStageColorAttachmentOutputBit)}
	submit := []vk.SubmitInfo{{
		SType: vk.StructureTypeSubmitInfo, WaitSemaphoreCount: 1, PWaitSemaphores: []vk.Semaphore{a.imageReady},
		PWaitDstStageMask: waitStage, CommandBufferCount: 1, PCommandBuffers: []vk.CommandBuffer{a.cmds[index]},
		SignalSemaphoreCount: 1, PSignalSemaphores: []vk.Semaphore{a.drawDone},
	}}
	check(vk.QueueSubmit(a.queue, 1, submit, a.frameFence), "QueueSubmit")
	present := vk.QueuePresent(a.queue, &vk.PresentInfo{
		SType: vk.StructureTypePresentInfo, WaitSemaphoreCount: 1, PWaitSemaphores: []vk.Semaphore{a.drawDone},
		SwapchainCount: 1, PSwapchains: []vk.Swapchain{a.swapchain}, PImageIndices: []uint32{index},
	})
	if present == vk.ErrorOutOfDate || present == vk.Suboptimal || a.resized {
		a.recreateSwapchain()
		a.resized = false
		return
	}
	check(present, "QueuePresent")
}

func (a *app) setupMotion() {
	seed := uint64(time.Now().UnixNano())
	a.rng = rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	a.orient = quat{w: 1}
	a.lastFrame = time.Now()
	a.pickSpin()
	a.omega = a.target
	a.pickDrift()
	a.spinScale = 1
	a.cubeScale = 1
	a.sizeTarget = 1
	a.recolor()
}

func (a *app) onKey(w *glfw.Window, key glfw.Key, _ int, action glfw.Action, _ glfw.ModifierKey) {
	if action != glfw.Press && action != glfw.Repeat {
		return
	}
	switch key {
	case glfw.KeyEscape:
		w.SetShouldClose(true)
	case glfw.KeyUp:
		a.spinScale = adjustSpin(a.spinScale, true)
	case glfw.KeyDown:
		a.spinScale = adjustSpin(a.spinScale, false)
	case glfw.KeyRight:
		a.sizeTarget = adjustSize(a.sizeTarget, a.scaleCap(), true)
	case glfw.KeyLeft:
		a.sizeTarget = adjustSize(a.sizeTarget, a.scaleCap(), false)
	}
}

func (a *app) scaleCap() float32 {
	w, h := a.window.GetFramebufferSize()
	if w <= 0 || h <= 0 {
		return maxCubeScale(1280.0 / 720.0)
	}
	return maxCubeScale(float32(w) / float32(h))
}

// pickDrift starts the cube sliding diagonally. The speed stays constant;
// only the direction flips when a corner hits the edge of the window.
func (a *app) pickDrift() {
	sx := 0.65 + a.rng.Float32()*0.35
	sy := 0.65 + a.rng.Float32()*0.35
	if a.rng.IntN(2) == 0 {
		sx = -sx
	}
	if a.rng.IntN(2) == 0 {
		sy = -sy
	}
	dir := norm([3]float32{sx, sy, 0})
	const speed = 0.45
	a.vel = [2]float32{dir[0] * speed, dir[1] * speed}
}

// pickSpin chooses a new spin direction and speed. The cube eases toward it
// instead of jumping, so the tumble stays smooth.
func (a *app) pickSpin() {
	raw := [3]float32{a.rng.Float32()*2 - 1, a.rng.Float32()*2 - 1, a.rng.Float32()*2 - 1}
	if dot(raw, raw) < 1e-8 {
		raw = [3]float32{0, 1, 0}
	}
	axis := norm(raw)
	speed := 0.8 + a.rng.Float32()*1.7
	a.target = [3]float32{axis[0] * speed, axis[1] * speed, axis[2] * speed}
	a.nextSpin = time.Now().Add(time.Duration(1500+a.rng.IntN(2500)) * time.Millisecond)
}

func (a *app) recolor() {
	for i := range a.colors {
		// Keep each channel away from black so a face stays easy to see.
		a.colors[i] = [4]float32{
			0.15 + a.rng.Float32()*0.85,
			0.15 + a.rng.Float32()*0.85,
			0.15 + a.rng.Float32()*0.85,
			1,
		}
	}
	a.nextColor = time.Now().Add(3 * time.Second)
}

func (a *app) writeFrame() {
	now := time.Now()
	dt := float32(now.Sub(a.lastFrame).Seconds())
	a.lastFrame = now
	if dt > 0.05 {
		dt = 0.05
	}
	blend := float32(2) * dt
	if blend > 1 {
		blend = 1
	}
	a.omega[0] += (a.target[0] - a.omega[0]) * blend
	a.omega[1] += (a.target[1] - a.omega[1]) * blend
	a.omega[2] += (a.target[2] - a.omega[2]) * blend
	speed := float32(math.Sqrt(float64(dot(a.omega, a.omega))))
	if speed > 0.0001 {
		axis := [3]float32{a.omega[0] / speed, a.omega[1] / speed, a.omega[2] / speed}
		a.orient = qnorm(qmul(axisAngle(axis, speed*a.spinScale*dt), a.orient))
	}
	if !now.Before(a.nextSpin) {
		a.pickSpin()
	}
	if !now.Before(a.nextColor) {
		a.recolor()
	}

	a.pos[0] += a.vel[0] * dt
	a.pos[1] += a.vel[1] * dt
	aspect := float32(a.extent.Width) / float32(a.extent.Height)
	if capScale := maxCubeScale(aspect); a.sizeTarget > capScale {
		a.sizeTarget = capScale
	}
	a.cubeScale = approachScale(a.cubeScale, a.sizeTarget, dt)
	a.bounce(aspect)

	right, up, _ := cameraAxes()
	shift := [3]float32{
		right[0]*a.pos[0] + up[0]*a.pos[1],
		right[1]*a.pos[0] + up[1]*a.pos[1],
		right[2]*a.pos[0] + up[2]*a.pos[1],
	}
	model := mul(translation(shift), mul(a.orient.mat(), scaling(a.cubeScale)))
	view := lookAt(cameraEye(), [3]float32{}, [3]float32{0, 1, 0})
	proj := perspective(cubeFovy, aspect, cubeNear, cubeFar)
	block := frameUniforms{
		mvp:    mul(proj, mul(view, model)),
		colors: a.colors,
	}
	vk.Memcopy(a.uniformPtr, byteSlice(unsafe.Pointer(&block), int(unsafe.Sizeof(block))))
}

// bounce puts the cube back on the edge and reverses the direction that
// carried it there. Hitting a corner reverses both, like the old DVD logo.
func (a *app) bounce(aspect float32) {
	xMin, xMax, yMin, yMax := screenLimits(a.orient.mat(), a.cubeScale, aspect, cameraDistance(), cubeFovy)
	if xMin < xMax {
		if a.pos[0] < xMin {
			a.pos[0] = xMin
			if a.vel[0] < 0 {
				a.vel[0] = -a.vel[0]
			}
		} else if a.pos[0] > xMax {
			a.pos[0] = xMax
			if a.vel[0] > 0 {
				a.vel[0] = -a.vel[0]
			}
		}
	}
	if yMin < yMax {
		if a.pos[1] < yMin {
			a.pos[1] = yMin
			if a.vel[1] < 0 {
				a.vel[1] = -a.vel[1]
			}
		} else if a.pos[1] > yMax {
			a.pos[1] = yMax
			if a.vel[1] > 0 {
				a.vel[1] = -a.vel[1]
			}
		}
	}
}

func (a *app) recreateSwapchain() {
	w, h := a.window.GetFramebufferSize()
	for w == 0 || h == 0 {
		glfw.WaitEvents()
		w, h = a.window.GetFramebufferSize()
	}
	check(vk.DeviceWaitIdle(a.device), "DeviceWaitIdle")
	a.destroySwapchainViews()
	a.createSwapchain()
	a.recordCommands()
}

func (a *app) destroySwapchainViews() {
	for _, fb := range a.framebuffers {
		vk.DestroyFramebuffer(a.device, fb, nil)
	}
	a.framebuffers = nil
	for _, view := range a.views {
		vk.DestroyImageView(a.device, view, nil)
	}
	a.views = nil
	if a.depthView != vk.NullImageView {
		vk.DestroyImageView(a.device, a.depthView, nil)
		a.depthView = vk.NullImageView
	}
	if a.depthImage != vk.NullImage {
		vk.DestroyImage(a.device, a.depthImage, nil)
		a.depthImage = vk.NullImage
	}
	if a.depthMem != vk.NullDeviceMemory {
		vk.FreeMemory(a.device, a.depthMem, nil)
		a.depthMem = vk.NullDeviceMemory
	}
	if a.swapchain != vk.NullSwapchain {
		vk.DestroySwapchain(a.device, a.swapchain, nil)
		a.swapchain = vk.NullSwapchain
	}
}

func (a *app) shutdown() {
	var noDevice vk.Device
	if a.device != noDevice {
		vk.DeviceWaitIdle(a.device)
		vk.DestroyFence(a.device, a.frameFence, nil)
		vk.DestroySemaphore(a.device, a.drawDone, nil)
		vk.DestroySemaphore(a.device, a.imageReady, nil)
		vk.DestroyCommandPool(a.device, a.cmdPool, nil)
		a.destroySwapchainViews()
		vk.DestroyPipeline(a.device, a.pipeline, nil)
		vk.DestroyPipelineLayout(a.device, a.pipeLayout, nil)
		vk.DestroyRenderPass(a.device, a.renderPass, nil)
		vk.DestroyDescriptorPool(a.device, a.descPool, nil)
		vk.DestroyDescriptorSetLayout(a.device, a.descLayout, nil)
		if a.uniformPtr != nil {
			vk.UnmapMemory(a.device, a.uniformMem)
		}
		vk.DestroyBuffer(a.device, a.uniformBuf, nil)
		vk.FreeMemory(a.device, a.uniformMem, nil)
		vk.DestroyBuffer(a.device, a.indexBuf, nil)
		vk.FreeMemory(a.device, a.indexMem, nil)
		vk.DestroyBuffer(a.device, a.vertBuf, nil)
		vk.FreeMemory(a.device, a.vertMem, nil)
		vk.DestroyDevice(a.device, nil)
	}
	var noInstance vk.Instance
	if a.instance != noInstance {
		vk.DestroySurface(a.instance, a.surface, nil)
		vk.DestroyInstance(a.instance, nil)
	}
	if a.window != nil {
		a.window.Destroy()
	}
	glfw.Terminate()
}

const hostMemory = vk.MemoryPropertyFlags(vk.MemoryPropertyHostVisibleBit | vk.MemoryPropertyHostCoherentBit)

func (a *app) hostBuffer(data []byte, usage vk.BufferUsageFlags) (vk.Buffer, vk.DeviceMemory) {
	buf, mem := a.createBuffer(vk.DeviceSize(len(data)), usage, hostMemory)
	var ptr unsafe.Pointer
	check(vk.MapMemory(a.device, mem, 0, vk.DeviceSize(len(data)), 0, &ptr), "MapMemory")
	vk.Memcopy(ptr, data)
	vk.UnmapMemory(a.device, mem)
	return buf, mem
}

func (a *app) createBuffer(size vk.DeviceSize, usage vk.BufferUsageFlags, flags vk.MemoryPropertyFlags) (vk.Buffer, vk.DeviceMemory) {
	info := vk.BufferCreateInfo{
		SType: vk.StructureTypeBufferCreateInfo, Size: size, Usage: usage, SharingMode: vk.SharingModeExclusive,
	}
	var buf vk.Buffer
	check(vk.CreateBuffer(a.device, &info, nil, &buf), "CreateBuffer")
	var req vk.MemoryRequirements
	vk.GetBufferMemoryRequirements(a.device, buf, &req)
	req.Deref()
	mem := a.alloc(req.Size, req.MemoryTypeBits, flags)
	check(vk.BindBufferMemory(a.device, buf, mem, 0), "BindBufferMemory")
	return buf, mem
}

func (a *app) bindImage(image vk.Image, flags vk.MemoryPropertyFlags) vk.DeviceMemory {
	var req vk.MemoryRequirements
	vk.GetImageMemoryRequirements(a.device, image, &req)
	req.Deref()
	mem := a.alloc(req.Size, req.MemoryTypeBits, flags)
	check(vk.BindImageMemory(a.device, image, mem, 0), "BindImageMemory")
	return mem
}

func (a *app) alloc(size vk.DeviceSize, typeBits uint32, flags vk.MemoryPropertyFlags) vk.DeviceMemory {
	index, ok := a.memoryType(typeBits, flags)
	if !ok {
		fatal("no suitable GPU memory type")
	}
	info := vk.MemoryAllocateInfo{SType: vk.StructureTypeMemoryAllocateInfo, AllocationSize: size, MemoryTypeIndex: index}
	var mem vk.DeviceMemory
	check(vk.AllocateMemory(a.device, &info, nil, &mem), "AllocateMemory")
	return mem
}

func (a *app) memoryType(typeBits uint32, flags vk.MemoryPropertyFlags) (uint32, bool) {
	for i, have := range a.memFlags {
		if typeBits&(1<<uint32(i)) != 0 && have&flags == flags {
			return uint32(i), true
		}
	}
	return 0, false
}

func loadSPIRV(name string) []uint32 {
	b, err := shaderFiles.ReadFile(name)
	if err != nil {
		fatal(err.Error())
	}
	if len(b)%4 != 0 {
		fatal(name + " is not a SPIR-V file")
	}
	out := make([]uint32, len(b)/4)
	for i := range out {
		out[i] = binary.LittleEndian.Uint32(b[i*4:])
	}
	return out
}

func spirvBytes(code []uint32) uint { return uint(len(code) * 4) }

func byteSlice(ptr unsafe.Pointer, n int) []byte {
	return unsafe.Slice((*byte)(ptr), n)
}

// cstr appends the trailing zero Vulkan's C API requires. A Go string does not have one.
func cstr(s string) string {
	if len(s) > 0 && s[len(s)-1] == 0 {
		return s
	}
	return s + "\x00"
}

func contains(list []string, want string) bool {
	for _, s := range list {
		if s == want {
			return true
		}
	}
	return false
}

func firstAlpha(flags vk.CompositeAlphaFlags) vk.CompositeAlphaFlagBits {
	for _, bit := range []vk.CompositeAlphaFlagBits{
		vk.CompositeAlphaPreMultipliedBit, vk.CompositeAlphaPostMultipliedBit, vk.CompositeAlphaInheritBit,
	} {
		if flags&vk.CompositeAlphaFlags(bit) != 0 {
			return bit
		}
	}
	return vk.CompositeAlphaOpaqueBit
}

func clampU32(v, lo, hi uint32) uint32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// store writes a Vulkan handle into the app without handing Vulkan the app
// struct itself. That struct holds ordinary Go pointers, which cgo rejects.
func store[T any](dst *T, fill func(*T)) {
	var v T
	fill(&v)
	*dst = v
}

func check(res vk.Result, what string) {
	if res != vk.Success {
		fatal(what + ": " + vk.Error(res).Error())
	}
}

func fatal(msg string) {
	fmt.Fprintln(os.Stderr, msg)
	os.Exit(1)
}
