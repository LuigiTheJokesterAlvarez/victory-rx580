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
