use std::process::Command;

use victory_shader::emit::spirv::emit_compute;
use victory_shader::gfx10::{Encoding, Fields, Instruction, Operand, Valu};
use victory_shader::ir::{Block, Exit, Inst, Program, Reg, Value};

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

#[test]
fn emits_valid_float_compute_module() {
    let words = emit_compute(&simple_float_add(), Value(3), [64, 1, 1]).unwrap();
    assert_eq!(words[0], 0x0723_0203);
    assert_eq!(words[1], 0x0001_0300);
    assert!(contains_opcode(&words, 129));
    assert!(contains_opcode(&words, 62));

    let path = std::env::temp_dir().join(format!("victory-shader-{}.spv", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    match Command::new("spirv-val").arg(&path).output() {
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
