use std::process::Command;

use victory_shader::emit::spirv::emit_compute;
use victory_shader::gfx10::{Encoding, Fields, Instruction, Operand, Valu};
use victory_shader::ir::{Block, Exit, Inst, Program, Reg, Value};

static NEXT_MODULE_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn mov_b32(dst: u8, value: u32, output: u32) -> Inst {
    Inst {
        machine: Instruction::new(0, Encoding::Vop1, 1, Vec::new()),
        fields: Fields::Valu(Valu {
            dst: Some(Operand::Vector {
                reg: dst,
                dwords: 1,
            }),
            src: vec![Operand::Literal(value)],
            ..Valu::default()
        }),
        reads: Vec::new(),
        writes: vec![(Reg::V(dst), Value(output))],
    }
}

fn simple_float_add() -> Program {
    Program {
        wave64: false,
        vgprs: 3,
        blocks: vec![Block {
            offset: 0,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: vec![
                mov_b32(0, 1.0f32.to_bits(), 1),
                mov_b32(1, 2.0f32.to_bits(), 2),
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
    }
}

fn integer_diamond(branch_opcode: u16) -> Program {
    let move_a = mov_b32(0, 7, 1);
    let move_b = mov_b32(1, 3, 2);
    let add = alu(
        Encoding::Vop2,
        0x025,
        2,
        vec![
            Operand::Vector { reg: 0, dwords: 1 },
            Operand::Vector { reg: 1, dwords: 1 },
        ],
        vec![(Reg::V(0), Value(1)), (Reg::V(1), Value(2))],
        Value(3),
        8,
    );
    let subtract = alu(
        Encoding::Vop2,
        0x026,
        3,
        vec![
            Operand::Vector { reg: 2, dwords: 1 },
            Operand::Vector { reg: 1, dwords: 1 },
        ],
        vec![(Reg::V(2), Value(3)), (Reg::V(1), Value(2))],
        Value(4),
        12,
    );
    let multiply = alu(
        Encoding::Vop3,
        0x169,
        4,
        vec![
            Operand::Vector { reg: 3, dwords: 1 },
            Operand::Vector { reg: 1, dwords: 1 },
        ],
        vec![(Reg::V(3), Value(4)), (Reg::V(1), Value(2))],
        Value(5),
        16,
    );
    let xor = alu(
        Encoding::Vop2,
        0x01d,
        5,
        vec![
            Operand::Vector { reg: 4, dwords: 1 },
            Operand::Vector { reg: 0, dwords: 1 },
        ],
        vec![(Reg::V(4), Value(5)), (Reg::V(0), Value(1))],
        Value(6),
        20,
    );
    let compare = Inst {
        machine: Instruction::new(20, Encoding::Sopc, 0x006, Vec::new()),
        fields: Fields::Sop {
            dst: None,
            src: vec![Operand::Literal(1), Operand::Literal(1)],
            imm: None,
        },
        reads: Vec::new(),
        writes: vec![(Reg::Scc, Value(7))],
    };
    let branch = Inst {
        machine: Instruction::new(24, Encoding::Sopp, branch_opcode, Vec::new()),
        fields: Fields::Sopp { imm: 1 },
        reads: vec![(Reg::Scc, Value(7))],
        writes: Vec::new(),
    };
    let and = alu(
        Encoding::Vop2,
        0x01b,
        6,
        vec![
            Operand::Vector { reg: 5, dwords: 1 },
            Operand::Vector { reg: 2, dwords: 1 },
        ],
        vec![(Reg::V(5), Value(6)), (Reg::V(2), Value(3))],
        Value(8),
        28,
    );

    Program {
        wave64: false,
        vgprs: 7,
        blocks: vec![
            Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![
                    move_a, move_b, add, subtract, multiply, xor, compare, branch,
                ],
                exit: Exit::Branch {
                    taken: 1,
                    not_taken: 2,
                },
            },
            Block {
                offset: 32,
                preds: vec![0],
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::Jump(3),
            },
            Block {
                offset: 36,
                preds: vec![0],
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::Jump(3),
            },
            Block {
                offset: 40,
                preds: vec![1, 2],
                phis: Vec::new(),
                insts: vec![and],
                exit: Exit::End,
            },
        ],
        inputs: Vec::new(),
    }
}

fn alu(
    encoding: Encoding,
    opcode: u16,
    dst: u8,
    sources: Vec<Operand>,
    reads: Vec<(Reg, Value)>,
    output: Value,
    offset: usize,
) -> Inst {
    Inst {
        machine: Instruction::new(offset, encoding, opcode, Vec::new()),
        fields: Fields::Valu(Valu {
            dst: Some(Operand::Vector {
                reg: dst,
                dwords: 1,
            }),
            src: sources,
            ..Valu::default()
        }),
        reads,
        writes: vec![(Reg::V(dst), output)],
    }
}

#[test]
fn emits_valid_float_compute_module() {
    let words = emit_compute(&simple_float_add(), Value(3), [64, 1, 1]).unwrap();
    assert_eq!(words[0], 0x0723_0203);
    assert_eq!(words[1], 0x0001_0300);
    assert!(contains_opcode(&words, 129));
    assert!(contains_opcode(&words, 62));

    validate_spirv(&words);
}

#[test]
fn rejects_program_inputs_outside_initial_subset() {
    let mut program = simple_float_add();
    program.inputs.push((Reg::V(3), Value(0)));
    assert!(matches!(
        emit_compute(&program, Value(3), [1, 1, 1]),
        Err(ir_error) if matches!(ir_error, victory_shader::ShaderError::Unsupported {
            what: "compute inputs",
            ..
        })
    ));
}

#[test]
fn emits_integer_ops_and_structured_branch() {
    let words = emit_compute(&integer_diamond(0x005), Value(8), [32, 1, 1]).unwrap();
    assert!(contains_opcode(&words, 128), "missing OpIAdd");
    assert!(contains_opcode(&words, 130), "missing OpISub");
    assert!(contains_opcode(&words, 132), "missing OpIMul");
    assert!(contains_opcode(&words, 198), "missing OpBitwiseXor");
    assert!(contains_opcode(&words, 199), "missing OpBitwiseAnd");
    assert!(contains_opcode(&words, 170), "missing OpIEqual");
    assert!(contains_opcode(&words, 247), "missing OpSelectionMerge");
    assert!(contains_opcode(&words, 250), "missing OpBranchConditional");
    validate_spirv(&words);

    let inverted = emit_compute(&integer_diamond(0x004), Value(8), [32, 1, 1]).unwrap();
    assert!(
        contains_opcode(&inverted, 168),
        "missing OpLogicalNot for SCC0 branch"
    );
    validate_spirv(&inverted);
}

#[test]
fn emits_reverse_subtract_shifts_and_bitwise_not() {
    for (encoding, opcode, expected_spirv_opcode) in [
        (Encoding::Vop2, 0x027, 130),
        (Encoding::Vop2, 0x016, 194),
        (Encoding::Vop2, 0x018, 195),
        (Encoding::Vop2, 0x01a, 196),
    ] {
        let program = binary_program(encoding, opcode);
        let words = emit_compute(&program, Value(3), [8, 1, 1]).unwrap();
        assert!(contains_opcode(&words, expected_spirv_opcode));
        validate_spirv(&words);
    }

    let program = unary_not_program();
    let words = emit_compute(&program, Value(2), [8, 1, 1]).unwrap();
    assert!(contains_opcode(&words, 200), "missing OpNot");
    validate_spirv(&words);
}

#[test]
fn emits_float_and_integer_min_max_variants() {
    for (opcode, ext_opcode) in [
        (0x00f, 37),
        (0x010, 40),
        (0x011, 39),
        (0x012, 42),
        (0x013, 38),
        (0x014, 41),
    ] {
        let program = binary_program(Encoding::Vop2, opcode);
        let words = emit_compute(&program, Value(3), [8, 1, 1]).unwrap();
        assert!(contains_glsl_ext_inst(&words, ext_opcode));
        validate_spirv(&words);
    }
}

#[test]
fn emits_xnor_as_xor_then_not() {
    let program = binary_program(Encoding::Vop2, 0x01e);
    let words = emit_compute(&program, Value(3), [8, 1, 1]).unwrap();
    assert!(contains_opcode(&words, 198), "missing OpBitwiseXor");
    assert!(contains_opcode(&words, 200), "missing OpNot");
    validate_spirv(&words);
}

fn binary_program(encoding: Encoding, opcode: u16) -> Program {
    let lhs = mov_b32(0, 5, 1);
    let rhs = mov_b32(1, 2, 2);
    let operation = Inst {
        machine: Instruction::new(8, encoding, opcode, Vec::new()),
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
    };
    Program {
        wave64: false,
        vgprs: 3,
        blocks: vec![Block {
            offset: 0,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: vec![lhs, rhs, operation],
            exit: Exit::End,
        }],
        inputs: Vec::new(),
    }
}

fn unary_not_program() -> Program {
    let source = mov_b32(0, 0x55aa, 1);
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
    Program {
        wave64: false,
        vgprs: 2,
        blocks: vec![Block {
            offset: 0,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: vec![source, operation],
            exit: Exit::End,
        }],
        inputs: Vec::new(),
    }
}

fn contains_opcode(words: &[u32], opcode: u16) -> bool {
    let mut offset = 5;
    while offset < words.len() {
        let count = (words[offset] >> 16) as usize;
        if words[offset] as u16 == opcode {
            return true;
        }
        offset += count;
    }
    false
}

fn contains_glsl_ext_inst(words: &[u32], ext_opcode: u32) -> bool {
    let mut offset = 5;
    while offset < words.len() {
        let count = (words[offset] >> 16) as usize;
        if words[offset] as u16 == 12 && count >= 5 && words[offset + 4] == ext_opcode {
            return true;
        }
        offset += count;
    }
    false
}

fn validate_spirv(words: &[u32]) {
    let unique_id = NEXT_MODULE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "victory-shader-{}-{unique_id}.spv",
        std::process::id()
    ));
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1"])
        .arg(&path)
        .output()
    {
        Ok(output) => assert!(
            output.status.success(),
            "spirv-val rejected emitted module: {}",
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => panic!("could not run spirv-val: {error}"),
    }
    let _ = std::fs::remove_file(path);
}
