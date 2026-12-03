//! Vulkan compute pipeline creation for SPIR-V emitted by `victory-shader`.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

/// A Vulkan descriptor binding in a pipeline layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescriptorBinding {
    pub binding: u32,
    pub descriptor_type: vk::DescriptorType,
    pub count: u32,
    pub stages: vk::ShaderStageFlags,
    pub immutable_samplers: Vec<vk::Sampler>,
}

impl DescriptorBinding {
    pub fn new(
        binding: u32,
        descriptor_type: vk::DescriptorType,
        count: u32,
        stages: vk::ShaderStageFlags,
    ) -> Self {
        Self {
            binding,
            descriptor_type,
            count,
            stages,
            immutable_samplers: Vec::new(),
        }
    }
}

/// Vulkan's direct equivalent of the resources visible to a pipeline: ordered
/// descriptor sets plus push-constant ranges. Set and binding numbers are the
/// shader's Vulkan coordinates; there is no hidden register-space conversion.
#[derive(Clone, Debug, Default)]
pub struct PipelineLayoutDescription {
    pub descriptor_sets: Vec<Vec<DescriptorBinding>>,
    pub push_constants: Vec<vk::PushConstantRange>,
}

impl PipelineLayoutDescription {
    pub fn single_set(bindings: impl IntoIterator<Item = DescriptorBinding>) -> Self {
        Self {
            descriptor_sets: vec![bindings.into_iter().collect()],
            push_constants: Vec::new(),
        }
    }
}

/// Explicit fixed-function state for a Vulkan graphics pipeline.
///
/// Viewport and scissor are dynamic. The caller sets both on its command
/// buffer before drawing. The render pass/subpass defines attachment formats.
pub struct GraphicsPipelineDescription<'a> {
    pub vertex_spirv: &'a [u32],
    pub fragment_spirv: Option<&'a [u32]>,
    pub layout: &'a PipelineLayoutDescription,
    pub render_pass: vk::RenderPass,
    pub subpass: u32,
    pub vertex_bindings: &'a [vk::VertexInputBindingDescription],
    pub vertex_attributes: &'a [vk::VertexInputAttributeDescription],
    pub topology: vk::PrimitiveTopology,
    pub polygon_mode: vk::PolygonMode,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub samples: vk::SampleCountFlags,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub blend_attachments: &'a [vk::PipelineColorBlendAttachmentState],
}

impl<'a> GraphicsPipelineDescription<'a> {
    pub fn new(
        vertex_spirv: &'a [u32],
        fragment_spirv: Option<&'a [u32]>,
        layout: &'a PipelineLayoutDescription,
        render_pass: vk::RenderPass,
        subpass: u32,
    ) -> Self {
        Self {
            vertex_spirv,
            fragment_spirv,
            layout,
            render_pass,
            subpass,
            vertex_bindings: &[],
            vertex_attributes: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            polygon_mode: vk::PolygonMode::FILL,
            cull_mode: vk::CullModeFlags::BACK,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            samples: vk::SampleCountFlags::TYPE_1,
            depth_test: false,
            depth_write: false,
            depth_compare: vk::CompareOp::LESS_OR_EQUAL,
            blend_attachments: &[],
        }
    }
}

struct PipelineLayoutHandles {
    device: ash::Device,
    layout: vk::PipelineLayout,
    descriptor_set_layouts: Vec<vk::DescriptorSetLayout>,
}

impl PipelineLayoutHandles {
    fn create(
        device: &ash::Device,
        description: &PipelineLayoutDescription,
    ) -> Result<Self, vk::Result> {
        let mut descriptor_set_layouts = Vec::with_capacity(description.descriptor_sets.len());
        for set in &description.descriptor_sets {
            let bindings: Vec<_> = set
                .iter()
                .map(|binding| {
                    let info = vk::DescriptorSetLayoutBinding::default()
                        .binding(binding.binding)
                        .descriptor_type(binding.descriptor_type)
                        .descriptor_count(binding.count)
                        .stage_flags(binding.stages);
                    if binding.immutable_samplers.is_empty() {
                        info
                    } else {
                        info.immutable_samplers(&binding.immutable_samplers)
                    }
                })
                .collect();
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            // SAFETY: all binding descriptions and immutable sampler arrays live through creation.
            match unsafe { device.create_descriptor_set_layout(&info, None) } {
                Ok(layout) => descriptor_set_layouts.push(layout),
                Err(error) => {
                    // SAFETY: layouts accumulated above are not referenced by another object.
                    unsafe {
                        for layout in descriptor_set_layouts {
                            device.destroy_descriptor_set_layout(layout, None);
                        }
                    }
                    return Err(error);
                }
            }
        }

        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&descriptor_set_layouts)
            .push_constant_ranges(&description.push_constants);
        // SAFETY: descriptor layouts and push-constant ranges live through creation.
        let layout = match unsafe { device.create_pipeline_layout(&info, None) } {
            Ok(layout) => layout,
            Err(error) => {
                // SAFETY: none of these layouts has a pipeline-layout parent on failure.
                unsafe {
                    for layout in descriptor_set_layouts {
                        device.destroy_descriptor_set_layout(layout, None);
                    }
                }
                return Err(error);
            }
        };

        Ok(Self {
            device: device.clone(),
            layout,
            descriptor_set_layouts,
        })
    }
}

impl Drop for PipelineLayoutHandles {
    fn drop(&mut self) {
        // SAFETY: this helper owns these handles; pipelines are dropped before this field.
        unsafe {
            self.device.destroy_pipeline_layout(self.layout, None);
            for layout in self.descriptor_set_layouts.drain(..) {
                self.device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}

/// A compute pipeline with its pipeline layout and descriptor-set layouts.
///
/// The handles belong to the `ash::Device` passed to [`ComputePipeline::create`].
/// It must be dropped before destroying that Vulkan device.
pub struct ComputePipeline {
    device: ash::Device,
    pipeline: vk::Pipeline,
    layout: PipelineLayoutHandles,
}

impl ComputePipeline {
    /// Creates a compute pipeline from SPIR-V and one descriptor-set layout.
    /// Bindings with immutable samplers should use [`Self::create_with_layout`].
    pub fn create(
        device: &ash::Device,
        spirv: &[u32],
        bindings: &[vk::DescriptorSetLayoutBinding<'_>],
    ) -> Result<Self, vk::Result> {
        if bindings
            .iter()
            .any(|binding| !binding.p_immutable_samplers.is_null())
        {
            return Err(vk::Result::ERROR_VALIDATION_FAILED_EXT);
        }
        let bindings = bindings
            .iter()
            .map(|binding| DescriptorBinding {
                binding: binding.binding,
                descriptor_type: binding.descriptor_type,
                count: binding.descriptor_count,
                stages: binding.stage_flags,
                immutable_samplers: Vec::new(),
            })
            .collect::<Vec<_>>();
        Self::create_with_layout(
            device,
            spirv,
            &PipelineLayoutDescription::single_set(bindings),
        )
    }

    pub fn create_with_layout(
        device: &ash::Device,
        spirv: &[u32],
        description: &PipelineLayoutDescription,
    ) -> Result<Self, vk::Result> {
        let layout = PipelineLayoutHandles::create(device, description)?;
        let shader_info = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: ash validates the handle; SPIR-V storage remains borrowed for this call.
        let shader_module = unsafe { device.create_shader_module(&shader_info, None)? };

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let pipeline_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout.layout)];
        // SAFETY: all pipeline inputs and referenced objects live through the call.
        let pipeline = match unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
        } {
            Ok(mut pipelines) => pipelines.remove(0),
            Err((pipelines, error)) => {
                // SAFETY: clean up any partial pipeline and its parent objects.
                unsafe {
                    for pipeline in pipelines {
                        device.destroy_pipeline(pipeline, None);
                    }
                    device.destroy_shader_module(shader_module, None);
                }
                return Err(error);
            }
        };

        // The created pipeline no longer depends on the shader module.
        unsafe { device.destroy_shader_module(shader_module, None) };

        Ok(Self {
            device: device.clone(),
            pipeline,
            layout,
        })
    }

    pub fn create_with_root_layout(
        device: &ash::Device,
        spirv: &[u32],
        root_layout: &crate::root_layout::RootLayoutPlan,
    ) -> Result<Self, vk::Result> {
        Self::create_with_layout(device, spirv, &root_layout.pipeline_layout)
    }

    pub fn handle(&self) -> vk::Pipeline {
        self.pipeline
    }

    pub fn layout(&self) -> vk::PipelineLayout {
        self.layout.layout
    }

    pub fn descriptor_set_layout(&self) -> Option<vk::DescriptorSetLayout> {
        self.descriptor_set_layouts().first().copied()
    }

    pub fn descriptor_set_layouts(&self) -> &[vk::DescriptorSetLayout] {
        &self.layout.descriptor_set_layouts
    }

    pub fn bind(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        // SAFETY: caller records into a live command buffer compatible with this pipeline.
        unsafe {
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline,
            )
        };
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        // SAFETY: this pipeline owns the handle and is dropped before its layout helper.
        unsafe { self.device.destroy_pipeline(self.pipeline, None) };
    }
}

/// A graphics pipeline and the Vulkan layout it uses.
pub struct GraphicsPipeline {
    device: ash::Device,
    pipeline: vk::Pipeline,
    layout: PipelineLayoutHandles,
}

impl GraphicsPipeline {
    pub fn create(
        device: &ash::Device,
        description: &GraphicsPipelineDescription<'_>,
    ) -> Result<Self, vk::Result> {
        let layout = PipelineLayoutHandles::create(device, description.layout)?;
        let mut modules = Vec::new();
        let vertex_info = vk::ShaderModuleCreateInfo::default().code(description.vertex_spirv);
        // SAFETY: vertex SPIR-V is borrowed only for this shader-module creation call.
        let vertex_module = unsafe { device.create_shader_module(&vertex_info, None)? };
        modules.push(vertex_module);
        let mut stages = vec![
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vertex_module)
                .name(c"main"),
        ];
        if let Some(fragment_spirv) = description.fragment_spirv {
            let fragment_info = vk::ShaderModuleCreateInfo::default().code(fragment_spirv);
            // SAFETY: fragment SPIR-V is borrowed only for this shader-module creation call.
            match unsafe { device.create_shader_module(&fragment_info, None) } {
                Ok(module) => {
                    modules.push(module);
                    stages.push(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::FRAGMENT)
                            .module(module)
                            .name(c"main"),
                    );
                }
                Err(error) => {
                    // SAFETY: vertex module is owned here and has no pipeline yet.
                    unsafe { device.destroy_shader_module(vertex_module, None) };
                    return Err(error);
                }
            }
        }

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(description.vertex_bindings)
            .vertex_attribute_descriptions(description.vertex_attributes);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(description.topology)
            .primitive_restart_enable(false);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(false)
            .rasterizer_discard_enable(false)
            .polygon_mode(description.polygon_mode)
            .cull_mode(description.cull_mode)
            .front_face(description.front_face)
            .depth_bias_enable(false)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(description.samples)
            .sample_shading_enable(false);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(description.depth_test)
            .depth_write_enable(description.depth_write)
            .depth_compare_op(description.depth_compare)
            .depth_bounds_test_enable(false)
            .stencil_test_enable(false);
        let blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false)
            .attachments(description.blend_attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout.layout)
            .render_pass(description.render_pass)
            .subpass(description.subpass)];
        // SAFETY: pipeline state and shader stages live through pipeline creation.
        let pipeline = match unsafe {
            device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None)
        } {
            Ok(mut pipelines) => pipelines.remove(0),
            Err((pipelines, error)) => {
                // SAFETY: release partial pipelines and modules on pipeline-creation failure.
                unsafe {
                    for pipeline in pipelines {
                        device.destroy_pipeline(pipeline, None);
                    }
                    for module in modules {
                        device.destroy_shader_module(module, None);
                    }
                }
                return Err(error);
            }
        };
        // Modules can be destroyed once the pipeline has been created.
        unsafe {
            for module in modules {
                device.destroy_shader_module(module, None);
            }
        }

        Ok(Self {
            device: device.clone(),
            pipeline,
            layout,
        })
    }

    pub fn handle(&self) -> vk::Pipeline {
        self.pipeline
    }

    pub fn layout(&self) -> vk::PipelineLayout {
        self.layout.layout
    }

    pub fn descriptor_set_layouts(&self) -> &[vk::DescriptorSetLayout] {
        &self.layout.descriptor_set_layouts
    }

    pub fn bind(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        // SAFETY: caller records into a compatible live graphics command buffer.
        unsafe {
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            )
        };
    }
}

impl Drop for GraphicsPipeline {
    fn drop(&mut self) {
        // SAFETY: this pipeline is destroyed before its pipeline-layout helper.
        unsafe { self.device.destroy_pipeline(self.pipeline, None) };
    }
}

/// Thread-safe, first-use pipeline cache. The closure runs once per key, even
/// when multiple rendering workers request the same pipeline concurrently.
/// A key must include all shader, layout, and fixed-function state that changes
/// the pipeline being created.
/// Pipeline values own their Vulkan handles and release them when the final
/// cache/user `Arc` is dropped.
pub struct LazyPipelineCache<K, V> {
    entries: Mutex<HashMap<K, Arc<OnceLock<Result<Arc<V>, vk::Result>>>>>,
}

impl<K, V> Default for LazyPipelineCache<K, V> {
    fn default() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }
}

impl<K, V> LazyPipelineCache<K, V>
where
    K: Eq + Hash + Clone,
    V: Send + Sync,
{
    pub fn get_or_create(
        &self,
        key: K,
        create: impl FnOnce() -> Result<V, vk::Result>,
    ) -> Result<Arc<V>, vk::Result> {
        let entry = {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            entries
                .entry(key)
                .or_insert_with(|| Arc::new(OnceLock::new()))
                .clone()
        };
        entry.get_or_init(|| create().map(Arc::new)).clone()
    }

    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drops cache-owned pipeline values. Call before destroying their Vulkan device.
    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn concurrent_requests_create_a_pipeline_once() {
        const WORKERS: usize = 8;
        let cache = Arc::new(LazyPipelineCache::<u32, usize>::default());
        let calls = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(std::sync::Barrier::new(WORKERS));
        let workers: Vec<_> = (0..WORKERS)
            .map(|_| {
                let cache = Arc::clone(&cache);
                let calls = Arc::clone(&calls);
                let gate = Arc::clone(&gate);
                std::thread::spawn(move || {
                    gate.wait();
                    cache
                        .get_or_create(0xfeed, || {
                            calls.fetch_add(1, Ordering::Relaxed);
                            Ok(42)
                        })
                        .unwrap()
                })
            })
            .collect();
        let values: Vec<_> = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect();

        assert!(values.iter().all(|value| Arc::ptr_eq(value, &values[0])));
        assert_eq!(*values[0], 42);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(cache.len(), 1);
        drop(values);
        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn lazy_cache_creates_once_and_reuses_the_value() {
        let cache = LazyPipelineCache::<u32, usize>::default();
        let calls = AtomicUsize::new(0);
        let first = cache
            .get_or_create(7, || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(42)
            })
            .unwrap();
        let second = cache
            .get_or_create(7, || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(99)
            })
            .unwrap();

        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(*first, 42);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert!(cache.is_empty());
    }
}
