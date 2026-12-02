fn main() {
    let gpus = victory_gpuvk::inspect_gpus().expect("Failed to inspect GPUs");
    let physical_devices = victory_gpuvk::PhysicalDeviceStore::enumerate()
        .expect("Failed to enumerate physical devices");

    for (i, gpu) in gpus.iter().enumerate() {
        println!("GPU {}: {} (Vulkan {})", i + 1, gpu.device_name, gpu.api_version);

        println!("Supports Mesh Shaders: {0:?}", gpu.mesh_shader_support.clone().unwrap());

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
