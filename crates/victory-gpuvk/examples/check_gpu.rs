use std::process::Command;

use victory_shader::emit::spirv::emit_compute;
use victory_shader::gfx10::{Encoding, Fields, Instruction, Operand, Valu};
use victory_shader::ir::{Block, Exit, Inst, Program, Reg, Value};

fn main() {
    run_spirv_smoke_test();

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

fn run_spirv_smoke_test() {
    let program = Program {
        wave64: false,
        vgprs: 3,
        blocks: vec![Block {
            offset: 0,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: vec![
                move_constant(0, 1.0f32.to_bits(), 1),
                move_constant(1, 2.0f32.to_bits(), 2),
                Inst {
                    machine: Instruction::new(8, Encoding::Vop2, 3, Vec::new()),
                    fields: Fields::Valu(Valu {
                        dst: Some(Operand::Vector { reg: 2, dwords: 1 }),
                        src: vec![
                            Operand::Vector { reg: 0, dwords: 1 },
                            Operand::Vector { reg: 1, dwords: 1 },
                        ],
                        ..Valu::default()
                    }),
                    reads: vec![(Reg::V(0), Value(1)), (Reg::V(1), Value(2))],
                    writes: vec![(Reg::V(2), Value(3))],
                },
            ],
            exit: Exit::End,
        }],
        inputs: Vec::new(),
    };

    let words = emit_compute(&program, Value(3), [64, 1, 1])
        .expect("SPIR-V backend failed to emit the smoke-test shader");
    assert_eq!(words[0], 0x0723_0203, "bad SPIR-V magic");
    assert_eq!(words[1], 0x0001_0300, "unexpected SPIR-V version");
    assert!(contains_spirv_opcode(&words, 129), "missing OpFAdd");
    assert!(contains_spirv_opcode(&words, 62), "missing OpStore");

    let path = std::env::temp_dir().join(format!("victory-gpuvk-check-{}.spv", std::process::id()));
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
            "spirv-val rejected emitted module: {}",
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            println!("spirv-val not installed; SPIR-V structural checks passed");
        }
        Err(error) => panic!("failed to run spirv-val: {error}"),
    }
    println!("victory-shader SPIR-V smoke test passed");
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
