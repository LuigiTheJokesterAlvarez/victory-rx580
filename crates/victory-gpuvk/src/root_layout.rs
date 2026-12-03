//! Vulkan layout planning for shader resource metadata.
//!
//! This is the Vulkan behavioral counterpart of the host root-signature
//! synthesis in `victory-gpu`: user data becomes push constants, root buffer
//! descriptors become descriptor-set bindings, and immediate samplers become
//! sampler bindings. No D3D12 blob or COM interface is involved.

use std::collections::BTreeMap;

use ash::vk;
use victory_shader::emit::{HostShader, StaticSampler};
use victory_shader::native::HwStage;

use crate::pipeline::{DescriptorBinding, PipelineLayoutDescription};

pub const SAMPLER_SET: u32 = 0;
pub const ROOT_BUFFER_SET: u32 = 1;
pub const CBV_BINDING_BASE: u32 = 0x0000;
pub const SRV_BINDING_BASE: u32 = 0x0100;
pub const UAV_BINDING_BASE: u32 = 0x0200;
pub const IMMEDIATE_SAMPLER_BINDING_BASE: u32 = 0x1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootBindingKind {
    Cbv { slot: u8 },
    Srv { slot: u8 },
    Uav { slot: u8 },
    ImmediateSampler { index: u32 },
    BackendOwned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootBinding {
    pub kind: RootBindingKind,
    pub set: u32,
    pub binding: u32,
    pub descriptor_type: vk::DescriptorType,
    pub stages: vk::ShaderStageFlags,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImmediateSamplerPlan {
    pub index: u32,
    pub stages: vk::ShaderStageFlags,
    pub source: StaticSampler,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserDataBinding {
    pub stage: vk::ShaderStageFlags,
    pub index: u32,
    pub root_slot: u8,
    pub root_dword: u32,
    pub root_type: victory_shader::native::RootType,
}

impl ImmediateSamplerPlan {
    pub fn to_vk_create_info(self) -> Result<vk::SamplerCreateInfo<'static>, RootLayoutError> {
        let reduction = (self.source.filter >> 7) & 3;
        if reduction >= 2 {
            return Err(RootLayoutError::SamplerReductionNeedsExtension);
        }
        let anisotropic = self.source.filter & 0x40 != 0;
        let min_filter = if anisotropic || self.source.filter & 0x10 != 0 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        let mag_filter = if anisotropic || self.source.filter & 0x04 != 0 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        let address_mode = |mode| match mode {
            1 => Ok(vk::SamplerAddressMode::REPEAT),
            2 => Ok(vk::SamplerAddressMode::MIRRORED_REPEAT),
            3 => Ok(vk::SamplerAddressMode::CLAMP_TO_EDGE),
            4 => Ok(vk::SamplerAddressMode::CLAMP_TO_BORDER),
            5 => Ok(vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE),
            _ => Err(RootLayoutError::InvalidSamplerAddressMode(mode)),
        };
        let [address_u, address_v, address_w] = self.source.address.map(address_mode);
        let compare_op = match self.source.comparison {
            1 => vk::CompareOp::NEVER,
            2 => vk::CompareOp::LESS,
            3 => vk::CompareOp::EQUAL,
            4 => vk::CompareOp::LESS_OR_EQUAL,
            5 => vk::CompareOp::GREATER,
            6 => vk::CompareOp::NOT_EQUAL,
            7 => vk::CompareOp::GREATER_OR_EQUAL,
            8 => vk::CompareOp::ALWAYS,
            value => return Err(RootLayoutError::InvalidComparison(value)),
        };
        let border_color = match self.source.border {
            0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            value => return Err(RootLayoutError::InvalidBorderColor(value)),
        };

        Ok(vk::SamplerCreateInfo::default()
            .mag_filter(mag_filter)
            .min_filter(min_filter)
            .mipmap_mode(if self.source.filter & 1 != 0 {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(address_u?)
            .address_mode_v(address_v?)
            .address_mode_w(address_w?)
            .mip_lod_bias(self.source.mip_lod_bias)
            .anisotropy_enable(anisotropic && self.source.max_anisotropy > 1)
            .max_anisotropy(self.source.max_anisotropy.max(1) as f32)
            .compare_enable(reduction == 1)
            .compare_op(compare_op)
            .min_lod(self.source.min_lod)
            .max_lod(self.source.max_lod)
            .border_color(border_color)
            .unnormalized_coordinates(false))
    }
}

#[derive(Debug, Clone)]
pub struct RootLayoutPlan {
    pub pipeline_layout: PipelineLayoutDescription,
    pub bindings: Vec<RootBinding>,
    pub user_data_dwords: u32,
    pub user_data: Vec<UserDataBinding>,
    pub immediate_samplers: Vec<ImmediateSamplerPlan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootLayoutError {
    UnsupportedStage,
    DynamicDescriptorHeapNeedsIndexing,
    MeshEmulationNeedsExtraLayout,
    PushConstantsTooLarge { bytes: u32 },
    BindingCollision { set: u32, binding: u32 },
    SamplerCollision { index: u32 },
    SamplerReductionNeedsExtension,
    InvalidSamplerAddressMode(u32),
    InvalidComparison(u32),
    InvalidBorderColor(u32),
}

impl std::fmt::Display for RootLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedStage => write!(f, "shader stage has no Vulkan stage mapping"),
            Self::DynamicDescriptorHeapNeedsIndexing => {
                write!(
                    f,
                    "dynamic descriptor heaps require a descriptor-indexing layout"
                )
            }
            Self::MeshEmulationNeedsExtraLayout => {
                write!(f, "mesh emulation needs its paired scratch-buffer layout")
            }
            Self::PushConstantsTooLarge { bytes } => {
                write!(
                    f,
                    "push-constant range of {bytes} bytes exceeds Vulkan's guaranteed limit"
                )
            }
            Self::BindingCollision { set, binding } => {
                write!(
                    f,
                    "incompatible shader resources collide at set {set}, binding {binding}"
                )
            }
            Self::SamplerCollision { index } => {
                write!(
                    f,
                    "shader stages use different immediate samplers at index {index}"
                )
            }
            Self::SamplerReductionNeedsExtension => {
                write!(
                    f,
                    "minimum/maximum sampler reduction needs VK_EXT_sampler_filter_minmax"
                )
            }
            Self::InvalidSamplerAddressMode(mode) => {
                write!(f, "unsupported console sampler address mode {mode}")
            }
            Self::InvalidComparison(value) => {
                write!(f, "invalid sampler comparison function {value}")
            }
            Self::InvalidBorderColor(value) => write!(f, "invalid sampler border color {value}"),
        }
    }
}

impl std::error::Error for RootLayoutError {}

impl RootLayoutPlan {
    pub fn from_shader(shader: &HostShader) -> Result<Self, RootLayoutError> {
        Self::from_shaders(&[shader])
    }

    pub fn from_shaders(shaders: &[&HostShader]) -> Result<Self, RootLayoutError> {
        let mut sets = [BTreeMap::<u32, DescriptorBinding>::new(), BTreeMap::new()];
        let mut bindings = BTreeMap::<(u32, u32), RootBinding>::new();
        let mut push_sizes = BTreeMap::<u32, u32>::new();
        let mut sampler_states = BTreeMap::<u32, (StaticSampler, vk::ShaderStageFlags)>::new();
        let mut user_data_dwords = 0;
        let mut user_data = Vec::new();

        for shader in shaders {
            if !shader.root_indexed_views.is_empty() {
                return Err(RootLayoutError::DynamicDescriptorHeapNeedsIndexing);
            }
            if shader.mesh_emulation.is_some() {
                return Err(RootLayoutError::MeshEmulationNeedsExtraLayout);
            }
            let stage = stage_flags(shader.stage)?;
            let dwords = shader.user_data_dwords();
            let push_bytes = dwords.saturating_mul(4);
            if push_bytes > 128 {
                return Err(RootLayoutError::PushConstantsTooLarge { bytes: push_bytes });
            }
            user_data_dwords = user_data_dwords.max(dwords);
            user_data.extend(shader.user_data.iter().map(|datum| UserDataBinding {
                stage,
                index: datum.index,
                root_slot: datum.slot,
                root_dword: datum.dword,
                root_type: datum.root,
            }));
            if push_bytes > 0 {
                push_sizes
                    .entry(stage.as_raw())
                    .and_modify(|size| *size = (*size).max(push_bytes))
                    .or_insert(push_bytes);
            }

            for &slot in &shader.root_cbvs {
                insert_root_binding(
                    &mut sets,
                    &mut bindings,
                    RootBindingKind::Cbv { slot },
                    ROOT_BUFFER_SET,
                    CBV_BINDING_BASE + u32::from(slot),
                    vk::DescriptorType::UNIFORM_BUFFER,
                    stage,
                )?;
            }
            for &slot in &shader.root_srvs {
                insert_root_binding(
                    &mut sets,
                    &mut bindings,
                    RootBindingKind::Srv { slot },
                    ROOT_BUFFER_SET,
                    SRV_BINDING_BASE + u32::from(slot),
                    vk::DescriptorType::STORAGE_BUFFER,
                    stage,
                )?;
            }
            for &slot in &shader.root_uavs {
                insert_root_binding(
                    &mut sets,
                    &mut bindings,
                    RootBindingKind::Uav { slot },
                    ROOT_BUFFER_SET,
                    UAV_BINDING_BASE + u32::from(slot),
                    vk::DescriptorType::STORAGE_BUFFER,
                    stage,
                )?;
            }
            for (index, &sampler) in shader.static_samplers.iter().enumerate() {
                let index = index as u32;
                match sampler_states.entry(index) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert((sampler, stage));
                    }
                    std::collections::btree_map::Entry::Occupied(mut entry) => {
                        let (existing, stages) = entry.get_mut();
                        if *existing != sampler {
                            return Err(RootLayoutError::SamplerCollision { index });
                        }
                        *stages |= stage;
                    }
                }
                insert_root_binding(
                    &mut sets,
                    &mut bindings,
                    RootBindingKind::ImmediateSampler { index },
                    SAMPLER_SET,
                    IMMEDIATE_SAMPLER_BINDING_BASE + index,
                    vk::DescriptorType::SAMPLER,
                    stage,
                )?;
            }
        }

        let push_constants = push_sizes
            .into_iter()
            .map(|(stage, size)| {
                vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::from_raw(stage))
                    .offset(0)
                    .size(size)
            })
            .collect();
        let immediate_samplers = sampler_states
            .into_iter()
            .map(|(index, (source, stages))| ImmediateSamplerPlan {
                index,
                source,
                stages,
            })
            .collect();

        Ok(Self {
            pipeline_layout: PipelineLayoutDescription {
                descriptor_sets: sets
                    .into_iter()
                    .map(|set| set.into_values().collect())
                    .collect(),
                push_constants,
            },
            bindings: bindings.into_values().collect(),
            user_data_dwords,
            user_data,
            immediate_samplers,
        })
    }

    /// Adds a Vulkan binding owned by the backend rather than the guest root
    /// metadata, such as a translation output or scratch buffer.
    pub fn add_backend_binding(
        &mut self,
        set: u32,
        binding: DescriptorBinding,
    ) -> Result<(), RootLayoutError> {
        let set_index = set as usize;
        if self.pipeline_layout.descriptor_sets.len() <= set_index {
            self.pipeline_layout
                .descriptor_sets
                .resize_with(set_index + 1, Vec::new);
        }
        let descriptor_set = &mut self.pipeline_layout.descriptor_sets[set_index];
        if descriptor_set.iter().any(|existing| existing.binding == binding.binding) {
            return Err(RootLayoutError::BindingCollision {
                set,
                binding: binding.binding,
            });
        }
        self.bindings.push(RootBinding {
            kind: RootBindingKind::BackendOwned,
            set,
            binding: binding.binding,
            descriptor_type: binding.descriptor_type,
            stages: binding.stages,
        });
        self.bindings.sort_by_key(|entry| (entry.set, entry.binding));
        descriptor_set.push(binding);
        descriptor_set.sort_by_key(|entry| entry.binding);
        Ok(())
    }
}

fn insert_root_binding(
    sets: &mut [BTreeMap<u32, DescriptorBinding>; 2],
    bindings: &mut BTreeMap<(u32, u32), RootBinding>,
    kind: RootBindingKind,
    set: u32,
    binding: u32,
    descriptor_type: vk::DescriptorType,
    stages: vk::ShaderStageFlags,
) -> Result<(), RootLayoutError> {
    let set_bindings = sets
        .get_mut(set as usize)
        .ok_or(RootLayoutError::BindingCollision { set, binding })?;
    if let Some(existing) = set_bindings.get_mut(&binding) {
        if existing.descriptor_type != descriptor_type || existing.count != 1 {
            return Err(RootLayoutError::BindingCollision { set, binding });
        }
        existing.stages |= stages;
    } else {
        set_bindings.insert(
            binding,
            DescriptorBinding::new(binding, descriptor_type, 1, stages),
        );
    }
    let entry = bindings.entry((set, binding)).or_insert(RootBinding {
        kind,
        set,
        binding,
        descriptor_type,
        stages,
    });
    if entry.kind != kind || entry.descriptor_type != descriptor_type {
        return Err(RootLayoutError::BindingCollision { set, binding });
    }
    entry.stages |= stages;
    Ok(())
}

fn stage_flags(stage: HwStage) -> Result<vk::ShaderStageFlags, RootLayoutError> {
    match stage {
        HwStage::Vs => Ok(vk::ShaderStageFlags::VERTEX),
        HwStage::Ps => Ok(vk::ShaderStageFlags::FRAGMENT),
        HwStage::Cs => Ok(vk::ShaderStageFlags::COMPUTE),
        HwStage::Ms => Ok(vk::ShaderStageFlags::MESH_EXT),
        HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs => {
            Err(RootLayoutError::UnsupportedStage)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader(stage: HwStage) -> HostShader {
        HostShader {
            stage,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            mesh_emulation: None,
        }
    }

    #[test]
    fn root_views_use_distinct_binding_namespaces() {
        let mut shader = shader(HwStage::Cs);
        shader.root_cbvs = vec![3];
        shader.root_srvs = vec![3];
        shader.root_uavs = vec![3];
        let plan = RootLayoutPlan::from_shader(&shader).unwrap();

        assert_eq!(plan.bindings.len(), 3);
        assert_eq!(plan.bindings[0].binding, CBV_BINDING_BASE + 3);
        assert_eq!(
            plan.bindings[0].descriptor_type,
            vk::DescriptorType::UNIFORM_BUFFER
        );
        assert_eq!(plan.bindings[1].binding, SRV_BINDING_BASE + 3);
        assert_eq!(
            plan.bindings[1].descriptor_type,
            vk::DescriptorType::STORAGE_BUFFER
        );
        assert_eq!(plan.bindings[2].binding, UAV_BINDING_BASE + 3);
        assert_eq!(plan.pipeline_layout.descriptor_sets[1].len(), 3);
    }

    #[test]
    fn user_data_becomes_stage_scoped_push_constants() {
        let mut shader = shader(HwStage::Vs);
        shader.user_data = vec![
            victory_shader::emit::UserData {
                index: 0,
                slot: 2,
                root: victory_shader::native::RootType::Constants,
                dword: 0,
            },
            victory_shader::emit::UserData {
                index: 5,
                slot: 2,
                root: victory_shader::native::RootType::Constants,
                dword: 5,
            },
        ];
        let plan = RootLayoutPlan::from_shader(&shader).unwrap();

        assert_eq!(plan.user_data_dwords, 8);
        assert_eq!(plan.pipeline_layout.push_constants.len(), 1);
        assert_eq!(plan.pipeline_layout.push_constants[0].size, 32);
        assert_eq!(
            plan.pipeline_layout.push_constants[0].stage_flags,
            vk::ShaderStageFlags::VERTEX
        );
        assert_eq!(plan.user_data.len(), 2);
        assert_eq!(plan.user_data[1].index, 5);
        assert_eq!(plan.user_data[1].root_slot, 2);
        assert_eq!(plan.user_data[1].root_dword, 5);
    }

    #[test]
    fn graphics_stages_merge_visibility_and_push_ranges() {
        let mut vertex = shader(HwStage::Vs);
        vertex.root_srvs = vec![2];
        vertex.user_data.push(victory_shader::emit::UserData {
            index: 0,
            slot: 1,
            root: victory_shader::native::RootType::Constants,
            dword: 0,
        });
        let mut pixel = shader(HwStage::Ps);
        pixel.root_srvs = vec![2];
        pixel.user_data.push(victory_shader::emit::UserData {
            index: 3,
            slot: 1,
            root: victory_shader::native::RootType::Constants,
            dword: 3,
        });
        let plan = RootLayoutPlan::from_shaders(&[&vertex, &pixel]).unwrap();

        assert_eq!(plan.bindings.len(), 1);
        assert_eq!(
            plan.bindings[0].stages,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT
        );
        assert_eq!(
            plan.pipeline_layout.descriptor_sets[1][0].stages,
            plan.bindings[0].stages
        );
        assert_eq!(plan.user_data_dwords, 4);
        assert_eq!(plan.pipeline_layout.push_constants.len(), 2);
        assert_eq!(plan.user_data.len(), 2);
    }

    #[test]
    fn immediate_sampler_maps_core_vk_state() {
        let mut shader = shader(HwStage::Ps);
        shader.static_samplers.push(StaticSampler {
            filter: 0x15,
            address: [1, 2, 4],
            mip_lod_bias: 0.5,
            max_anisotropy: 1,
            comparison: 4,
            border: 0,
            min_lod: 1.0,
            max_lod: 5.0,
        });
        let plan = RootLayoutPlan::from_shader(&shader).unwrap();
        let sampler = plan.immediate_samplers[0].to_vk_create_info().unwrap();

        assert_eq!(sampler.min_filter, vk::Filter::LINEAR);
        assert_eq!(sampler.mag_filter, vk::Filter::LINEAR);
        assert_eq!(sampler.address_mode_u, vk::SamplerAddressMode::REPEAT);
        assert_eq!(
            sampler.address_mode_v,
            vk::SamplerAddressMode::MIRRORED_REPEAT
        );
        assert_eq!(
            sampler.address_mode_w,
            vk::SamplerAddressMode::CLAMP_TO_BORDER
        );
        assert_eq!(sampler.compare_enable, vk::FALSE);
        assert_eq!(
            sampler.border_color,
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        );
        assert_eq!(
            plan.bindings[0].descriptor_type,
            vk::DescriptorType::SAMPLER
        );
    }

    #[test]
    fn min_max_sampler_reduction_requires_extension_support() {
        let mut shader = shader(HwStage::Ps);
        shader.static_samplers.push(StaticSampler {
            filter: 0x115,
            address: [3; 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 4,
            border: 0,
            min_lod: 0.0,
            max_lod: 1.0,
        });
        let plan = RootLayoutPlan::from_shader(&shader).unwrap();
        assert!(matches!(
            plan.immediate_samplers[0].to_vk_create_info(),
            Err(RootLayoutError::SamplerReductionNeedsExtension)
        ));
    }

    #[test]
    fn graphics_stages_must_agree_on_shared_static_sampler() {
        let mut vertex = shader(HwStage::Vs);
        let sampler = StaticSampler {
            filter: 0,
            address: [1; 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 4,
            border: 0,
            min_lod: 0.0,
            max_lod: 1.0,
        };
        vertex.static_samplers.push(sampler);
        let mut pixel = shader(HwStage::Ps);
        pixel.static_samplers.push(StaticSampler {
            filter: 0x15,
            ..sampler
        });

        assert!(matches!(
            RootLayoutPlan::from_shaders(&[&vertex, &pixel]),
            Err(RootLayoutError::SamplerCollision { index: 0 })
        ));
    }

    #[test]
    fn dynamic_heap_indexing_is_not_silently_misrepresented() {
        let mut shader = shader(HwStage::Cs);
        shader
            .root_indexed_views
            .push(victory_shader::resource::RootIndexedView {
                table_slot: 0,
                constant_slot: 1,
                constant_dword: 0,
                byte_offset: 0,
                shift: 0,
            });
        assert!(matches!(
            RootLayoutPlan::from_shader(&shader),
            Err(RootLayoutError::DynamicDescriptorHeapNeedsIndexing)
        ));
    }
}
