use ash::{Entry, vk};
use std::collections::BTreeMap;
use std::ffi::CStr;

#[derive(Debug)]
pub struct PhysicalDeviceState {
    handle: vk::PhysicalDevice,
    properties: vk::PhysicalDeviceProperties,
    features: vk::PhysicalDeviceFeatures,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
}

impl PhysicalDeviceState {
    pub fn handle(&self) -> vk::PhysicalDevice {
        self.handle
    }

    pub fn properties(&self) -> &vk::PhysicalDeviceProperties {
        &self.properties
    }

    pub fn features(&self) -> &vk::PhysicalDeviceFeatures {
        &self.features
    }

    pub fn memory_properties(&self) -> &vk::PhysicalDeviceMemoryProperties {
        &self.memory_properties
    }
}

pub struct PhysicalDeviceStore {
    entry: Entry,
    instance: ash::Instance,
    devices: Vec<PhysicalDeviceState>,
}

impl PhysicalDeviceStore {
    pub fn enumerate() -> Result<Self, Box<dyn std::error::Error>> {
        // SAFETY: Loads the system Vulkan loader dynamically via ash.
        let entry = unsafe { Entry::load()? };
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"victory-gpuvk")
            .api_version(vk::API_VERSION_1_3);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

        // SAFETY: Standard Vulkan instance creation.
        let instance = unsafe { entry.create_instance(&create_info, None)? };
        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devices) => devices,
            Err(error) => {
                // SAFETY: The instance was successfully created above.
                unsafe { instance.destroy_instance(None) };
                return Err(error.into());
            }
        };

        let devices = physical_devices
            .into_iter()
            .map(|handle| {
                // SAFETY: The physical device belongs to the live instance.
                let (properties, features, memory_properties) = unsafe {
                    (
                        instance.get_physical_device_properties(handle),
                        instance.get_physical_device_features(handle),
                        instance.get_physical_device_memory_properties(handle),
                    )
                };
                PhysicalDeviceState {
                    handle,
                    properties,
                    features,
                    memory_properties,
                }
            })
            .collect();

        Ok(Self {
            entry,
            instance,
            devices,
        })
    }

    pub fn devices(&self) -> &[PhysicalDeviceState] {
        &self.devices
    }
}

impl Drop for PhysicalDeviceStore {
    fn drop(&mut self) {
        // Keep the loaded entry alive until after the instance is destroyed.
        let _ = &self.entry;
        // SAFETY: The store owns this instance and no device children are created here.
        unsafe { self.instance.destroy_instance(None) };
    }
}

#[derive(Debug, Clone)]
pub enum MeshShaderSupport {
    Native,
    Fallback
}
#[derive(Debug, Clone)]
pub struct GpuReport {
    pub device_name: String,
    pub api_version: String,
    pub driver_info: String,
    /// like a python dictionary
    pub features_and_extensions: BTreeMap<String, bool>,
    pub mesh_shader_support: Option<MeshShaderSupport>,
}

pub fn inspect_gpus() -> Result<Vec<GpuReport>, Box<dyn std::error::Error>> {
    // SAFETY: Loads the system Vulkan loader dynamically via ash.
    let entry = unsafe { Entry::load()? };

    let app_info = vk::ApplicationInfo::default()
        .application_name(c"victory-gpuvk-checker")
        .api_version(vk::API_VERSION_1_3);

    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    // SAFETY: Standard Vulkan instance creation.
    let instance = unsafe { entry.create_instance(&create_info, None)? };

    // SAFETY: Instance is valid.
    let physical_devices = unsafe { instance.enumerate_physical_devices()? };
    let mut reports = Vec::new();

    // Extensions you specifically care about checking (will show `false` if missing)
    let tracked_extensions = [
        "VK_EXT_mesh_shader",
        "VK_EXT_descriptor_buffer",
        "VK_EXT_descriptor_indexing",
        "VK_EXT_robustness2",
        "VK_EXT_custom_border_color",
        "VK_EXT_extended_dynamic_state",
        "VK_EXT_extended_dynamic_state2",
        "VK_EXT_extended_dynamic_state3",
        "VK_KHR_push_descriptor",
        "VK_KHR_dynamic_rendering",
        "VK_KHR_synchronization2",
    ];

    for pdev in physical_devices {
        // Initialize our "Python dict"
        let mut dict: BTreeMap<String, bool> = BTreeMap::new();

        // 1. Pre-populate tracked extensions as `false` so missing ones still appear
        for &ext in &tracked_extensions {
            dict.insert(ext.to_string(), false);
        }

        // 2. Query all extensions supported by the GPU and set them to `true`
        // SAFETY: Physical device handle is valid.
        let ext_props = unsafe { instance.enumerate_device_extension_properties(pdev)? };
        for ext in &ext_props {
            // SAFETY: Vulkan guarantees extension_name is a valid NUL-terminated string.
            let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            dict.insert(name, true);
        }

        // 3. Query Vulkan 1.2 & 1.3 core features and add them to the same dict
        let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vk12)
            .push_next(&mut vk13);

        // SAFETY: All pNext structs remain alive on the stack during the call.
        unsafe {
            instance.get_physical_device_features2(pdev, &mut features2);
        }

        dict.insert("feature.timelineSemaphore".into(), vk12.timeline_semaphore == vk::TRUE);
        dict.insert("feature.descriptorIndexing".into(), vk12.descriptor_indexing == vk::TRUE);
        dict.insert(
            "feature.descriptorBindingPartiallyBound".into(),
            vk12.descriptor_binding_partially_bound == vk::TRUE,
        );
        dict.insert(
            "feature.runtimeDescriptorArray".into(),
            vk12.runtime_descriptor_array == vk::TRUE,
        );
        dict.insert(
            "feature.nonUniformIndexing".into(),
            vk12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE,
        );
        dict.insert("feature.bufferDeviceAddress".into(), vk12.buffer_device_address == vk::TRUE);
        dict.insert("feature.dynamicRendering".into(), vk13.dynamic_rendering == vk::TRUE);
        dict.insert("feature.synchronization2".into(), vk13.synchronization2 == vk::TRUE);

        // 4. Get device name and driver info
        let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver_props);

        // SAFETY: driver_props remains alive on the stack during the call.
        unsafe {
            instance.get_physical_device_properties2(pdev, &mut props2);
        }

        let props = props2.properties;
        // SAFETY: Strings are guaranteed NUL-terminated by Vulkan.
        let (device_name, driver_info) = unsafe {
            (
                CStr::from_ptr(props.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned(),
                CStr::from_ptr(driver_props.driver_info.as_ptr())
                    .to_string_lossy()
                    .into_owned(),
            )
        };

        let api_version = format!(
            "{}.{}.{}",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version),
        );

        let mesh_shader_support = if dict.get("VK_EXT_mesh_shader") == Some(&true) {
            Some(MeshShaderSupport::Native)
        } else {
            Some(MeshShaderSupport::Fallback)
        };

        reports.push(GpuReport {
            device_name,
            api_version,
            driver_info,
            features_and_extensions: dict,
            mesh_shader_support,
        });
    }

    // SAFETY: No child objects exist on this temporary instance.
    unsafe {
        instance.destroy_instance(None);
    }

    Ok(reports)
}
