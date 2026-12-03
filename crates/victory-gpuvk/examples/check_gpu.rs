use std::process::Command;
use std::{ffi::CString, ptr};

use ash::{Entry, vk};
use victory_shader::emit::spirv::emit_compute;
use victory_shader::emit::HostShader;
use victory_shader::gfx10::{Encoding, Fields, Instruction, Operand, Valu};
use victory_shader::ir::{Block, Exit, Inst, Program, Reg, Value};
use victory_shader::native::HwStage;

fn main() {
    run_spirv_smoke_test();
    run_windowed_compute_fire_test().expect("Vulkan compute fire test failed");

    let gpus = victory_gpuvk::inspect_gpus().expect("Failed to inspect GPUs");
    let physical_devices = victory_gpuvk::PhysicalDeviceStore::enumerate()
        .expect("Failed to enumerate physical devices");

    for (i, gpu) in gpus.iter().enumerate() {
        println!(
            "GPU {}: {} (Vulkan {})",
            i + 1,
            gpu.device_name,
            gpu.api_version
        );

        println!(
            "Supports Mesh Shaders: {0:?}",
            gpu.mesh_shader_support.clone().unwrap()
        );

        //println!("{:#?}", gpu.features_and_extensions);
    }

    for (i, device) in physical_devices.devices().iter().enumerate() {
        let properties = device.properties();
        println!(
            "Physical device {} state: handle={:?}, type={:?}, memory types={}, geometry shader={}",
            i + 1,
            device.handle(),
            properties.device_type,
            device.memory_properties().memory_type_count,
            device.features().geometry_shader != 0,
        );
    }

    match victory_gpuvk::dxgi::adapter_info() {
        Some(adapter) => {
            println!(
                "DXGI adapter: {} (vendor {:#06x}, device {:#06x})",
                adapter.name, adapter.vendor_id, adapter.device_id
            );
            println!(
                "DXGI memory: {} MiB device-local, {} MiB shared",
                adapter.dedicated_video_memory / (1 << 20),
                adapter.shared_system_memory / (1 << 20),
            );
        }
        None => println!("DXGI adapter: no Vulkan physical device"),
    }
}

#[cfg(target_os = "linux")]
fn run_windowed_compute_fire_test() -> Result<(), Box<dyn std::error::Error>> {
    let mut window = X11Window::create()?;
    let output = run_vulkan_compute()?;
    assert_eq!(output.len(), 64);
    let expected = 16.0f32.to_bits();
    assert!(
        output.iter().all(|&value| value == expected),
        "compute shader output mismatch: expected {expected:#010x}, got {output:?}"
    );
    println!(
        "Vulkan compute fire test passed: {} outputs equal 16.0f32 ({expected:#010x})",
        output.len()
    );
    window.set_title(&format!(
        "Vulkan compute passed: {} outputs equal 16.0. Press a key or close this window.",
        output.len()
    ));
    window.draw_compute_result(&output);
    window.wait_until_closed();
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn run_windowed_compute_fire_test() -> Result<(), Box<dyn std::error::Error>> {
    let output = run_vulkan_compute()?;
    let expected = 16.0f32.to_bits();
    assert_eq!(output.len(), 64);
    assert!(output.iter().all(|&value| value == expected));
    println!("Vulkan compute fire test passed without an X11 window");
    Ok(())
}

fn run_vulkan_compute() -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    const OUTPUT_COUNT: usize = 64;
    const BUFFER_SIZE: vk::DeviceSize = (OUTPUT_COUNT * size_of::<u32>()) as vk::DeviceSize;

    let entry = unsafe { Entry::load()? };
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"victory-gpuvk-fire-test")
        .api_version(vk::API_VERSION_1_1);
    let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = unsafe { entry.create_instance(&instance_info, None)? };

    let (physical_device, queue_family_index) = unsafe {
        instance
            .enumerate_physical_devices()?
            .into_iter()
            .find_map(|physical_device| {
                instance
                    .get_physical_device_queue_family_properties(physical_device)
                    .into_iter()
                    .enumerate()
                    .find(|(_, family)| {
                        family.queue_count > 0
                            && family.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    })
                    .map(|(index, _)| (physical_device, index as u32))
            })
    }
    .ok_or("no Vulkan compute queue found")?;

    let queue_priorities = [1.0];
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family_index)
        .queue_priorities(&queue_priorities)];
    let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
    let device = unsafe { instance.create_device(physical_device, &device_info, None)? };
    let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

    let buffer_info = vk::BufferCreateInfo::default()
        .size(BUFFER_SIZE)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&buffer_info, None)? };
    let memory_requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let memory_properties =
        unsafe { instance.get_physical_device_memory_properties(physical_device) };
    let memory_type_index = (0..memory_properties.memory_type_count)
        .find(|&index| {
            memory_requirements.memory_type_bits & (1 << index) != 0
                && memory_properties.memory_types[index as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })
        .ok_or("no host-visible Vulkan memory type for compute output")?;
    let coherent = memory_properties.memory_types[memory_type_index as usize]
        .property_flags
        .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
    let allocation_info = vk::MemoryAllocateInfo::default()
        .allocation_size(memory_requirements.size)
        .memory_type_index(memory_type_index);
    let buffer_memory = unsafe { device.allocate_memory(&allocation_info, None)? };
    unsafe { device.bind_buffer_memory(buffer, buffer_memory, 0)? };

    let mut root_layout = fire_test_root_layout();
    root_layout.add_backend_binding(
        0,
        victory_gpuvk::pipeline::DescriptorBinding::new(
            0,
            vk::DescriptorType::STORAGE_BUFFER,
            1,
            vk::ShaderStageFlags::COMPUTE,
        ),
    )?;
    let descriptor_pool_size = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)];
    let descriptor_pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(&descriptor_pool_size);
    let descriptor_pool = unsafe { device.create_descriptor_pool(&descriptor_pool_info, None)? };
    let spirv = emit_compute(&float_alu_program(), Value(5), [64, 1, 1])?;
    let layout_key = (
        root_layout
            .bindings
            .iter()
            .map(|binding| {
                (
                    binding.set,
                    binding.binding,
                    binding.descriptor_type.as_raw(),
                    binding.stages.as_raw(),
                )
            })
            .collect::<Vec<_>>(),
        root_layout.user_data_dwords,
    );
    let pipeline_cache = victory_gpuvk::pipeline::LazyPipelineCache::default();
    let compute_pipeline = pipeline_cache.get_or_create((spirv.clone(), layout_key), || {
        victory_gpuvk::pipeline::ComputePipeline::create_with_root_layout(&device, &spirv, &root_layout)
    })?;
    let set_layouts = compute_pipeline.descriptor_set_layouts();
    let descriptor_set_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&set_layouts[..1]);
    let descriptor_set = unsafe { device.allocate_descriptor_sets(&descriptor_set_info)?[0] };
    let buffer_descriptors = [vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(BUFFER_SIZE)];
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(descriptor_set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buffer_descriptors)];
    unsafe { device.update_descriptor_sets(&writes, &[]) };

    let command_pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(queue_family_index)
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    let command_pool = unsafe { device.create_command_pool(&command_pool_info, None)? };
    let command_buffer_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let command_buffer = unsafe { device.allocate_command_buffers(&command_buffer_info)?[0] };
    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe {
        device.begin_command_buffer(command_buffer, &begin_info)?;
        compute_pipeline.bind(&device, command_buffer);
        device.cmd_bind_descriptor_sets(
            command_buffer,
            vk::PipelineBindPoint::COMPUTE,
            compute_pipeline.layout(),
            0,
            &[descriptor_set],
            &[],
        );
        device.cmd_dispatch(command_buffer, 1, 1, 1);
        let memory_barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &memory_barrier,
            &[],
            &[],
        );
        device.end_command_buffer(command_buffer)?;
        let command_buffers = [command_buffer];
        let submits = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
        device.queue_submit(queue, &submits, vk::Fence::null())?;
        device.queue_wait_idle(queue)?;
    }

    let mapped =
        unsafe { device.map_memory(buffer_memory, 0, BUFFER_SIZE, vk::MemoryMapFlags::empty())? };
    if !coherent {
        let mapped_range = [vk::MappedMemoryRange::default()
            .memory(buffer_memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        unsafe { device.invalidate_mapped_memory_ranges(&mapped_range)? };
    }
    let output = unsafe { std::slice::from_raw_parts(mapped.cast::<u32>(), OUTPUT_COUNT).to_vec() };
    unsafe { device.unmap_memory(buffer_memory) };

    unsafe {
        device.destroy_command_pool(command_pool, None);
    }
    drop(compute_pipeline);
    pipeline_cache.clear();
    unsafe {
        device.destroy_descriptor_pool(descriptor_pool, None);
        device.destroy_buffer(buffer, None);
        device.free_memory(buffer_memory, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }

    Ok(output)
}

fn fire_test_root_layout() -> victory_gpuvk::root_layout::RootLayoutPlan {
    let guest_shader = HostShader {
        stage: HwStage::Cs,
        dxil: Vec::new(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: vec![0],
        root_indexed_views: Vec::new(),
        mesh_emulation: None,
    };
    victory_gpuvk::root_layout::RootLayoutPlan::from_shader(&guest_shader)
        .expect("fire-test guest root metadata should translate to Vulkan")
}

#[cfg(target_os = "linux")]
struct X11Window {
    display: *mut XDisplay,
    window: XWindowHandle,
    graphics_context: XGC,
    delete_atom: XAtom,
    output: Vec<u32>,
}

#[cfg(target_os = "linux")]
impl X11Window {
    fn create() -> Result<Self, Box<dyn std::error::Error>> {
        let display = unsafe { XOpenDisplay(ptr::null()) };
        if display.is_null() {
            return Err("could not open X11 display".into());
        }
        let screen = unsafe { XDefaultScreen(display) };
        let root = unsafe { XRootWindow(display, screen) };
        let window =
            unsafe { XCreateSimpleWindow(display, root, 40, 40, 640, 240, 1, 0, 0x202020) };
        let graphics_context = unsafe { XCreateGC(display, window, 0, ptr::null_mut()) };
        if graphics_context.is_null() {
            unsafe {
                XDestroyWindow(display, window);
                XCloseDisplay(display);
            }
            return Err("could not create X11 graphics context".into());
        }
        let title = CString::new("Vulkan compute fire test")?;
        unsafe {
            XStoreName(display, window, title.as_ptr());
            XSelectInput(display, window, ((1 << 0) | (1 << 15)) as XLong);
        }
        let delete_name = CString::new("WM_DELETE_WINDOW")?;
        let delete_atom = unsafe { XInternAtom(display, delete_name.as_ptr(), 0) };
        unsafe {
            XSetWMProtocols(
                display,
                window,
                &delete_atom as *const XAtom as *mut XAtom,
                1,
            );
            XMapRaised(display, window);
            XFlush(display);
        }
        Ok(Self {
            display,
            window,
            graphics_context,
            delete_atom,
            output: Vec::new(),
        })
    }

    fn set_title(&self, title: &str) {
        if let Ok(title) = CString::new(title) {
            unsafe {
                XStoreName(self.display, self.window, title.as_ptr());
                XFlush(self.display);
            }
        }
    }

    fn wait_until_closed(&self) {
        loop {
            let mut event = XEvent { pad: [0; 24] };
            unsafe { XNextEvent(self.display, &mut event) };
            let event_type = unsafe { event.type_ };
            if event_type == 12 {
                self.render_compute_result();
                continue;
            }
            if event_type == 33 {
                let client = unsafe { event.client };
                if unsafe { client.data.l[0] as XAtom } == self.delete_atom {
                    break;
                }
            }
        }
    }

    fn draw_compute_result(&mut self, output: &[u32]) {
        self.output.clear();
        self.output.extend_from_slice(output);
        self.render_compute_result();
    }

    fn render_compute_result(&self) {
        let baseline = 188;
        let max_height = 132.0;
        unsafe {
            XClearWindow(self.display, self.window);
            XSetForeground(self.display, self.graphics_context, 0x00e7_e7e7);
            let heading = b"Vulkan compute output: one storage-buffer value per invocation";
            XDrawString(
                self.display,
                self.window,
                self.graphics_context,
                18,
                28,
                heading.as_ptr().cast(),
                heading.len() as i32,
            );

            XSetForeground(self.display, self.graphics_context, 0x006b_7280);
            XFillRectangle(
                self.display,
                self.window,
                self.graphics_context,
                18,
                baseline,
                604,
                1,
            );

            XSetForeground(self.display, self.graphics_context, 0x0048_c9b0);
            for (index, &bits) in self.output.iter().enumerate() {
                let value = f32::from_bits(bits);
                let height = ((value / 16.0) * max_height).round().clamp(2.0, max_height) as u32;
                let x = 24 + index as i32 * 9;
                let y = baseline - height as i32;
                XFillRectangle(
                    self.display,
                    self.window,
                    self.graphics_context,
                    x,
                    y,
                    7,
                    height,
                );
            }

            let summary = format!(
                "{} invocations | first result: {:.1} | expected: 16.0",
                self.output.len(),
                self.output
                    .first()
                    .map_or(0.0, |bits| f32::from_bits(*bits))
            );
            if let Ok(summary) = CString::new(summary) {
                XSetForeground(self.display, self.graphics_context, 0x00e7_e7e7);
                XDrawString(
                    self.display,
                    self.window,
                    self.graphics_context,
                    18,
                    218,
                    summary.as_ptr(),
                    summary.as_bytes().len() as i32,
                );
            }
            XFlush(self.display);
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for X11Window {
    fn drop(&mut self) {
        unsafe {
            XFreeGC(self.display, self.graphics_context);
            XDestroyWindow(self.display, self.window);
            XCloseDisplay(self.display);
        }
    }
}

#[cfg(target_os = "linux")]
type XWindowHandle = std::ffi::c_ulong;
#[cfg(target_os = "linux")]
type XGC = *mut XGCStruct;
#[cfg(target_os = "linux")]
type XAtom = std::ffi::c_ulong;
#[cfg(target_os = "linux")]
type XLong = std::ffi::c_long;

#[cfg(target_os = "linux")]
#[repr(C)]
struct XDisplay {
    _private: [u8; 0],
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct XGCStruct {
    _private: [u8; 0],
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
union XClientMessageData {
    b: [std::ffi::c_char; 20],
    s: [std::ffi::c_short; 10],
    l: [XLong; 5],
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct XClientMessageEvent {
    type_: std::ffi::c_int,
    serial: XAtom,
    send_event: std::ffi::c_int,
    display: *mut XDisplay,
    window: XWindowHandle,
    message_type: XAtom,
    format: std::ffi::c_int,
    data: XClientMessageData,
}

#[cfg(target_os = "linux")]
#[repr(C)]
union XEvent {
    type_: std::ffi::c_int,
    client: XClientMessageEvent,
    pad: [XLong; 24],
}

#[cfg(target_os = "linux")]
#[link(name = "X11")]
unsafe extern "C" {
    fn XOpenDisplay(name: *const std::ffi::c_char) -> *mut XDisplay;
    fn XDefaultScreen(display: *mut XDisplay) -> std::ffi::c_int;
    fn XRootWindow(display: *mut XDisplay, screen: std::ffi::c_int) -> XWindowHandle;
    fn XCreateSimpleWindow(
        display: *mut XDisplay,
        parent: XWindowHandle,
        x: std::ffi::c_int,
        y: std::ffi::c_int,
        width: u32,
        height: u32,
        border_width: u32,
        border: XLong,
        background: XLong,
    ) -> XWindowHandle;
    fn XStoreName(
        display: *mut XDisplay,
        window: XWindowHandle,
        name: *const std::ffi::c_char,
    ) -> std::ffi::c_int;
    fn XCreateGC(
        display: *mut XDisplay,
        drawable: XWindowHandle,
        value_mask: XLong,
        values: *mut std::ffi::c_void,
    ) -> XGC;
    fn XSetForeground(display: *mut XDisplay, gc: XGC, foreground: XLong) -> std::ffi::c_int;
    fn XFillRectangle(
        display: *mut XDisplay,
        drawable: XWindowHandle,
        gc: XGC,
        x: std::ffi::c_int,
        y: std::ffi::c_int,
        width: u32,
        height: u32,
    ) -> std::ffi::c_int;
    fn XDrawString(
        display: *mut XDisplay,
        drawable: XWindowHandle,
        gc: XGC,
        x: std::ffi::c_int,
        y: std::ffi::c_int,
        string: *const std::ffi::c_char,
        length: std::ffi::c_int,
    ) -> std::ffi::c_int;
    fn XClearWindow(display: *mut XDisplay, window: XWindowHandle) -> std::ffi::c_int;
    fn XFreeGC(display: *mut XDisplay, gc: XGC) -> std::ffi::c_int;
    fn XSelectInput(
        display: *mut XDisplay,
        window: XWindowHandle,
        event_mask: XLong,
    ) -> std::ffi::c_int;
    fn XInternAtom(
        display: *mut XDisplay,
        name: *const std::ffi::c_char,
        only_if_exists: std::ffi::c_int,
    ) -> XAtom;
    fn XSetWMProtocols(
        display: *mut XDisplay,
        window: XWindowHandle,
        protocols: *mut XAtom,
        count: std::ffi::c_int,
    ) -> std::ffi::c_int;
    fn XMapRaised(display: *mut XDisplay, window: XWindowHandle) -> std::ffi::c_int;
    fn XFlush(display: *mut XDisplay) -> std::ffi::c_int;
    fn XNextEvent(display: *mut XDisplay, event: *mut XEvent) -> std::ffi::c_int;
    fn XDestroyWindow(display: *mut XDisplay, window: XWindowHandle) -> std::ffi::c_int;
    fn XCloseDisplay(display: *mut XDisplay) -> std::ffi::c_int;
}

fn run_spirv_smoke_test() {
    println!("SPIR-V smoke tests:");

    run_spirv_subtest(
        "float move/add/sub/mul",
        &float_alu_program(),
        Value(5),
        &[129, 131, 133, 62],
    );
    run_spirv_subtest(
        "inline float constant",
        &inline_constant_program(),
        Value(3),
        &[129, 124, 62],
    );
    run_spirv_subtest(
        "integer add/sub/mul",
        &integer_alu_program(),
        Value(5),
        &[128, 130, 132, 62],
    );
    run_spirv_subtest(
        "integer bitwise and/or/xor",
        &integer_bitwise_program(),
        Value(5),
        &[199, 197, 198, 62],
    );
    for (name, opcode, spirv_opcode) in [
        ("reverse unsigned subtract", 0x027, 130),
        ("logical shift right", 0x016, 194),
        ("arithmetic shift right", 0x018, 195),
        ("logical shift left", 0x01a, 196),
    ] {
        run_spirv_subtest(
            name,
            &extra_binary_program(opcode),
            Value(3),
            &[spirv_opcode, 62],
        );
    }
    run_spirv_subtest(
        "bitwise xnor",
        &extra_binary_program(0x01e),
        Value(3),
        &[198, 200, 62],
    );
    for (name, gfx_opcode, glsl_opcode) in [
        ("float minimum", 0x00f, 37),
        ("float maximum", 0x010, 40),
        ("signed integer minimum", 0x011, 39),
        ("signed integer maximum", 0x012, 42),
        ("unsigned integer minimum", 0x013, 38),
        ("unsigned integer maximum", 0x014, 41),
    ] {
        run_spirv_ext_subtest(name, &min_max_program(gfx_opcode), Value(3), glsl_opcode);
    }
    run_spirv_subtest("bitwise not", &bitwise_not_program(), Value(2), &[200, 62]);

    for (name, compare_opcode, spirv_opcode) in [
        ("SCC equal signed", 0x000, 170),
        ("SCC not-equal signed", 0x001, 171),
        ("SCC greater signed", 0x002, 173),
        ("SCC greater-equal signed", 0x003, 175),
        ("SCC less signed", 0x004, 177),
        ("SCC less-equal signed", 0x005, 179),
        ("SCC equal unsigned", 0x006, 170),
        ("SCC not-equal unsigned", 0x007, 171),
        ("SCC greater unsigned", 0x008, 172),
        ("SCC greater-equal unsigned", 0x009, 174),
        ("SCC less unsigned", 0x00a, 176),
        ("SCC less-equal unsigned", 0x00b, 178),
    ] {
        run_spirv_subtest(
            name,
            &comparison_diamond(compare_opcode, 0x005),
            Value(4),
            &[spirv_opcode, 247, 250, 62],
        );
    }

    run_spirv_subtest(
        "structured branch on SCC1",
        &comparison_diamond(0x006, 0x005),
        Value(4),
        &[170, 247, 250, 62],
    );
    run_spirv_subtest(
        "structured branch on SCC0",
        &comparison_diamond(0x006, 0x004),
        Value(4),
        &[168, 170, 247, 250, 62],
    );

    let mut input_program = linear_program(vec![move_constant(0, 1, 1)], 1);
    input_program.inputs.push((Reg::V(0), Value(1)));
    assert!(emit_compute(&input_program, Value(1), [1, 1, 1]).is_err());
    assert!(emit_compute(&linear_program(Vec::new(), 0), Value(0), [0, 1, 1]).is_err());
    let mut phi_program = linear_program(vec![move_constant(0, 1, 1)], 1);
    phi_program.blocks[0].phis.push(victory_shader::ir::Phi {
        reg: Reg::V(0),
        value: Value(2),
        args: Vec::new(),
    });
    assert!(emit_compute(&phi_program, Value(1), [1, 1, 1]).is_err());
    println!("  unsupported-input, phi, and zero-workgroup guards: passed");
    println!("victory-shader SPIR-V smoke tests passed");
}

fn run_spirv_subtest(name: &str, program: &Program, result: Value, required_opcodes: &[u16]) {
    let words = emit_compute(program, result, [64, 1, 1])
        .unwrap_or_else(|error| panic!("{name}: SPIR-V emission failed: {error}"));
    validate_spirv_words(name, &words, required_opcodes);
}

fn run_spirv_ext_subtest(name: &str, program: &Program, result: Value, glsl_opcode: u32) {
    let words = emit_compute(program, result, [64, 1, 1])
        .unwrap_or_else(|error| panic!("{name}: SPIR-V emission failed: {error}"));
    assert!(
        contains_glsl_ext_inst(&words, glsl_opcode),
        "{name}: missing GLSL.std.450 instruction {glsl_opcode}"
    );
    validate_spirv_words(name, &words, &[12, 62]);
}

fn validate_spirv_words(name: &str, words: &[u32], required_opcodes: &[u16]) {
    assert_eq!(words[0], 0x0723_0203, "{name}: bad SPIR-V magic");
    assert_eq!(words[1], 0x0001_0300, "{name}: unexpected SPIR-V version");
    for &opcode in required_opcodes {
        assert!(
            contains_spirv_opcode(&words, opcode),
            "{name}: missing opcode {opcode}"
        );
    }

    static NEXT_MODULE_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let unique_id = NEXT_MODULE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "victory-gpuvk-check-{}-{unique_id}.spv",
        std::process::id()
    ));
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    std::fs::write(&path, bytes).expect("failed to write temporary SPIR-V module");
    let validation = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(path);
    match validation {
        Ok(output) => assert!(
            output.status.success(),
            "{name}: spirv-val rejected module: {}",
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            println!("  {name}: structural checks passed (spirv-val unavailable)");
            return;
        }
        Err(error) => panic!("{name}: failed to run spirv-val: {error}"),
    }
    println!("  {name}: passed");
}

fn float_alu_program() -> Program {
    let a = move_constant(0, 8.0f32.to_bits(), 1);
    let b = move_constant(1, 2.0f32.to_bits(), 2);
    let add = alu(Encoding::Vop2, 0x003, 2, 0, Value(1), 1, Value(2), 3, 8);
    let sub = alu(Encoding::Vop2, 0x004, 3, 2, Value(3), 1, Value(2), 4, 12);
    let mul = alu(Encoding::Vop2, 0x008, 4, 3, Value(4), 1, Value(2), 5, 16);
    linear_program(vec![a, b, add, sub, mul], 5)
}

fn inline_constant_program() -> Program {
    let inline_one = Inst {
        machine: Instruction::new(0, Encoding::Vop1, 1, Vec::new()),
        fields: Fields::Valu(Valu {
            dst: Some(Operand::Vector { reg: 0, dwords: 1 }),
            src: vec![Operand::Const(242)],
            ..Valu::default()
        }),
        reads: Vec::new(),
        writes: vec![(Reg::V(0), Value(1))],
    };
    let two = move_constant(1, 2.0f32.to_bits(), 2);
    let add = alu(Encoding::Vop2, 0x003, 2, 0, Value(1), 1, Value(2), 3, 8);
    linear_program(vec![inline_one, two, add], 3)
}

fn integer_alu_program() -> Program {
    let a = move_constant(0, 20, 1);
    let b = move_constant(1, 3, 2);
    let add = alu(Encoding::Vop2, 0x025, 2, 0, Value(1), 1, Value(2), 3, 8);
    let sub = alu(Encoding::Vop2, 0x026, 3, 2, Value(3), 1, Value(2), 4, 12);
    let mul = alu(Encoding::Vop3, 0x169, 4, 3, Value(4), 1, Value(2), 5, 16);
    linear_program(vec![a, b, add, sub, mul], 5)
}

fn integer_bitwise_program() -> Program {
    let a = move_constant(0, 0xf0, 1);
    let b = move_constant(1, 0x0f, 2);
    let and = alu(Encoding::Vop2, 0x01b, 2, 0, Value(1), 1, Value(2), 3, 8);
    let or = alu(Encoding::Vop2, 0x01c, 3, 0, Value(1), 1, Value(2), 4, 12);
    let xor = alu(Encoding::Vop2, 0x01d, 4, 2, Value(3), 3, Value(4), 5, 16);
    linear_program(vec![a, b, and, or, xor], 5)
}

fn min_max_program(opcode: u16) -> Program {
    let is_float = matches!(opcode, 0x00f | 0x010);
    let lhs_bits = if is_float { 8.0f32.to_bits() } else { 8 };
    let rhs_bits = if is_float { 2.0f32.to_bits() } else { 2 };
    let lhs = move_constant(0, lhs_bits, 1);
    let rhs = move_constant(1, rhs_bits, 2);
    let operation = alu(Encoding::Vop2, opcode, 2, 0, Value(1), 1, Value(2), 3, 8);
    linear_program(vec![lhs, rhs, operation], 3)
}

fn extra_binary_program(opcode: u16) -> Program {
    let lhs = move_constant(0, 5, 1);
    let rhs = move_constant(1, 2, 2);
    let operation = alu(Encoding::Vop2, opcode, 2, 0, Value(1), 1, Value(2), 3, 8);
    linear_program(vec![lhs, rhs, operation], 3)
}

fn bitwise_not_program() -> Program {
    let source = move_constant(0, 0x55aa, 1);
    let operation = Inst {
        machine: Instruction::new(4, Encoding::Vop1, 0x037, Vec::new()),
        fields: Fields::Valu(Valu {
            dst: Some(Operand::Vector { reg: 1, dwords: 1 }),
            src: vec![Operand::Vector { reg: 0, dwords: 1 }],
            ..Valu::default()
        }),
        reads: vec![(Reg::V(0), Value(1))],
        writes: vec![(Reg::V(1), Value(2))],
    };
    linear_program(vec![source, operation], 2)
}

fn comparison_diamond(compare_opcode: u16, branch_opcode: u16) -> Program {
    let left = move_constant(0, 7, 1);
    let right = move_constant(1, 3, 2);
    let compare = Inst {
        machine: Instruction::new(8, Encoding::Sopc, compare_opcode, Vec::new()),
        fields: Fields::Sop {
            dst: None,
            src: vec![Operand::Literal(7), Operand::Literal(3)],
            imm: None,
        },
        reads: Vec::new(),
        writes: vec![(Reg::Scc, Value(3))],
    };
    let branch = Inst {
        machine: Instruction::new(12, Encoding::Sopp, branch_opcode, Vec::new()),
        fields: Fields::Sopp { imm: 1 },
        reads: vec![(Reg::Scc, Value(3))],
        writes: Vec::new(),
    };
    let merge = alu(Encoding::Vop2, 0x01b, 2, 0, Value(1), 1, Value(2), 4, 20);
    diamond_program(vec![left, right, compare, branch], merge)
}

fn alu(
    encoding: Encoding,
    opcode: u16,
    dst: u8,
    lhs_register: u8,
    lhs_value: Value,
    rhs_register: u8,
    rhs_value: Value,
    output: u32,
    offset: usize,
) -> Inst {
    Inst {
        machine: Instruction::new(offset, encoding, opcode, Vec::new()),
        fields: Fields::Valu(Valu {
            dst: Some(Operand::Vector {
                reg: dst,
                dwords: 1,
            }),
            src: vec![
                Operand::Vector {
                    reg: lhs_register,
                    dwords: 1,
                },
                Operand::Vector {
                    reg: rhs_register,
                    dwords: 1,
                },
            ],
            ..Valu::default()
        }),
        reads: vec![
            (Reg::V(lhs_register), lhs_value),
            (Reg::V(rhs_register), rhs_value),
        ],
        writes: vec![(Reg::V(dst), Value(output))],
    }
}

fn linear_program(instructions: Vec<Inst>, vgprs: u16) -> Program {
    Program {
        wave64: false,
        vgprs,
        blocks: vec![Block {
            offset: 0,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: instructions,
            exit: Exit::End,
        }],
        inputs: Vec::new(),
    }
}

fn diamond_program(entry: Vec<Inst>, merge: Inst) -> Program {
    Program {
        wave64: false,
        vgprs: 3,
        blocks: vec![
            Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: entry,
                exit: Exit::Branch {
                    taken: 1,
                    not_taken: 2,
                },
            },
            Block {
                offset: 16,
                preds: vec![0],
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::Jump(3),
            },
            Block {
                offset: 20,
                preds: vec![0],
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::Jump(3),
            },
            Block {
                offset: 24,
                preds: vec![1, 2],
                phis: Vec::new(),
                insts: vec![merge],
                exit: Exit::End,
            },
        ],
        inputs: Vec::new(),
    }
}

fn move_constant(register: u8, bits: u32, value: u32) -> Inst {
    Inst {
        machine: Instruction::new(0, Encoding::Vop1, 1, Vec::new()),
        fields: Fields::Valu(Valu {
            dst: Some(Operand::Vector {
                reg: register,
                dwords: 1,
            }),
            src: vec![Operand::Literal(bits)],
            ..Valu::default()
        }),
        reads: Vec::new(),
        writes: vec![(Reg::V(register), Value(value))],
    }
}

fn contains_spirv_opcode(words: &[u32], opcode: u16) -> bool {
    let mut offset = 5;
    while offset < words.len() {
        let word_count = (words[offset] >> 16) as usize;
        if word_count == 0 || offset + word_count > words.len() {
            return false;
        }
        if words[offset] as u16 == opcode {
            return true;
        }
        offset += word_count;
    }
    false
}

fn contains_glsl_ext_inst(words: &[u32], glsl_opcode: u32) -> bool {
    let mut offset = 5;
    while offset < words.len() {
        let word_count = (words[offset] >> 16) as usize;
        if words[offset] as u16 == 12 && word_count >= 5 && words[offset + 4] == glsl_opcode {
            return true;
        }
        if word_count == 0 {
            return false;
        }
        offset += word_count;
    }
    false
}
