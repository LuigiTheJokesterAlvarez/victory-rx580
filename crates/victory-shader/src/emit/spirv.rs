//! Initial Vulkan compute backend for constant-fed GFX10 IR.
//!
//! This backend supports a small ALU set (including arithmetic, min/max,
//! shifts, and bitwise operations) and one structured selection diamond. It
//! writes one selected SSA value per invocation to a storage buffer at set 0,
//! binding 0. Inputs, phi nodes, and other CFG shapes are rejected.

use std::collections::HashMap;

use crate::ShaderError;
use crate::gfx10::{Fields, Operand};
use crate::ir::{self, Exit, Reg, Value};

const MAGIC: u32 = 0x0723_0203;
const VERSION_1_3: u32 = 0x0001_0300;

const OP_CAPABILITY: u16 = 17;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IADD: u16 = 128;
const OP_ISUB: u16 = 130;
const OP_IMUL: u16 = 132;
const OP_FADD: u16 = 129;
const OP_FSUB: u16 = 131;
const OP_FMUL: u16 = 133;
const OP_BITCAST: u16 = 124;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_BITWISE_NOT: u16 = 200;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_LOGICAL_NOT: u16 = 168;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_S_LESS_THAN_EQUAL: u16 = 179;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_LABEL: u16 = 248;
const OP_SELECTION_MERGE: u16 = 247;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

const DECORATION_BLOCK: u32 = 2;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;
const DECORATION_BUILT_IN: u32 = 11;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

const STORAGE_CLASS_INPUT: u32 = 1;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;

/// Emits a compute SPIR-V module. `result` is stored once for each global
/// invocation to a uint runtime array at descriptor set 0, binding 0.
pub fn emit_compute(
    program: &ir::Program,
    result: Value,
    local_size: [u32; 3],
) -> Result<Vec<u32>, ShaderError> {
    if local_size.contains(&0) {
        return Err(unsupported("zero compute workgroup dimension"));
    }
    if !program.inputs.is_empty() {
        return Err(unsupported("compute inputs"));
    }
    let diamond = validate_control_flow(program)?;

    let mut ids = Ids::default();
    let void_ty = ids.next();
    let bool_ty = ids.next();
    let u32_ty = ids.next();
    let f32_ty = ids.next();
    let uvec3_ty = ids.next();
    let runtime_array_ty = ids.next();
    let output_struct_ty = ids.next();
    let ptr_input_uvec3_ty = ids.next();
    let ptr_storage_struct_ty = ids.next();
    let ptr_storage_u32_ty = ids.next();
    let function_ty = ids.next();
    let function_id = ids.next();
    let glsl_ext_inst_set = ids.next();
    let global_id = ids.next();
    let output_buffer = ids.next();

    let mut constants = HashMap::<u32, u32>::new();
    let mut value_ids = HashMap::<Value, u32>::new();
    let mut function = Vec::new();
    let labels: Vec<_> = (0..program.blocks.len()).map(|_| ids.next()).collect();
    let label_id = labels[0];
    emit(
        &mut function,
        OP_FUNCTION,
        &[void_ty, function_id, 0, function_ty],
    );
    emit(&mut function, OP_LABEL, &[label_id]);

    let invocation_vector = ids.next();
    emit(
        &mut function,
        OP_LOAD,
        &[uvec3_ty, invocation_vector, global_id],
    );
    let invocation_index = ids.next();
    emit(
        &mut function,
        OP_COMPOSITE_EXTRACT,
        &[u32_ty, invocation_index, invocation_vector, 0],
    );
    let zero = constant(&mut ids, &mut constants, &mut function, u32_ty, 0);

    for (block_index, block) in program.blocks.iter().enumerate() {
        if block_index != 0 {
            emit(&mut function, OP_LABEL, &[labels[block_index]]);
        }
        for instruction in &block.insts {
            let name = instruction.name();
            if matches!(
                name,
                "s_endpgm" | "s_endpgm_saved" | "s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1"
            ) {
                continue;
            }
            match &instruction.fields {
                Fields::Valu(valu) => lower_valu(
                    instruction,
                    valu,
                    &mut value_ids,
                    &mut ids,
                    &mut constants,
                    &mut function,
                    u32_ty,
                    f32_ty,
                    glsl_ext_inst_set,
                )?,
                Fields::Sop { src, .. } if name.starts_with("s_cmp_") => lower_compare(
                    instruction,
                    src,
                    &mut value_ids,
                    &mut ids,
                    &mut constants,
                    &mut function,
                    u32_ty,
                    bool_ty,
                )?,
                _ => return Err(unsupported("instruction encoding")),
            }
        }

        match block.exit {
            Exit::Jump(target) => emit(&mut function, OP_BRANCH, &[labels[target]]),
            Exit::Branch { taken, not_taken } => {
                let shape = diamond.ok_or_else(|| unsupported("conditional control flow"))?;
                let branch = block
                    .insts
                    .last()
                    .ok_or_else(|| unsupported("branch without an SCC instruction"))?;
                let condition_value = branch
                    .read(Reg::Scc)
                    .and_then(|value| value_ids.get(&value).copied())
                    .ok_or_else(|| unsupported("branch SCC is not defined"))?;
                let condition = if shape.branch_on_zero {
                    let inverted = ids.next();
                    emit(
                        &mut function,
                        OP_LOGICAL_NOT,
                        &[bool_ty, inverted, condition_value],
                    );
                    inverted
                } else {
                    condition_value
                };
                emit(&mut function, OP_SELECTION_MERGE, &[labels[shape.merge], 0]);
                emit(
                    &mut function,
                    OP_BRANCH_CONDITIONAL,
                    &[condition, labels[taken], labels[not_taken]],
                );
            }
            Exit::End => {
                let result_id = value_ids
                    .get(&result)
                    .copied()
                    .ok_or_else(|| unsupported("requested result was not emitted"))?;
                let output_pointer = ids.next();
                emit(
                    &mut function,
                    OP_ACCESS_CHAIN,
                    &[
                        ptr_storage_u32_ty,
                        output_pointer,
                        output_buffer,
                        zero,
                        invocation_index,
                    ],
                );
                emit(&mut function, OP_STORE, &[output_pointer, result_id]);
                emit(&mut function, OP_RETURN, &[]);
            }
            Exit::Indirect => return Err(unsupported("indirect control flow")),
        }
    }
    emit(&mut function, OP_FUNCTION_END, &[]);

    let mut capabilities = Vec::new();
    emit(&mut capabilities, OP_CAPABILITY, &[1]);

    let mut extended_instruction_imports = Vec::new();
    emit(
        &mut extended_instruction_imports,
        OP_EXT_INST_IMPORT,
        &[glsl_ext_inst_set, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0],
    );

    let mut memory_model = Vec::new();
    emit(&mut memory_model, OP_MEMORY_MODEL, &[0, 1]);

    let mut entry = Vec::new();
    emit(
        &mut entry,
        OP_ENTRY_POINT,
        &[5, function_id, 0x6e69_616d, 0, global_id],
    );
    emit(
        &mut entry,
        OP_EXECUTION_MODE,
        &[function_id, 17, local_size[0], local_size[1], local_size[2]],
    );

    let mut annotations = Vec::new();
    emit(
        &mut annotations,
        OP_DECORATE,
        &[runtime_array_ty, DECORATION_ARRAY_STRIDE, 4],
    );
    emit(
        &mut annotations,
        OP_DECORATE,
        &[output_struct_ty, DECORATION_BLOCK],
    );
    emit(
        &mut annotations,
        OP_MEMBER_DECORATE,
        &[output_struct_ty, 0, DECORATION_OFFSET, 0],
    );
    emit(
        &mut annotations,
        OP_DECORATE,
        &[global_id, DECORATION_BUILT_IN, BUILTIN_GLOBAL_INVOCATION_ID],
    );
    emit(
        &mut annotations,
        OP_DECORATE,
        &[output_buffer, DECORATION_DESCRIPTOR_SET, 0],
    );
    emit(
        &mut annotations,
        OP_DECORATE,
        &[output_buffer, DECORATION_BINDING, 0],
    );

    let mut declarations = Vec::new();
    emit(&mut declarations, OP_TYPE_VOID, &[void_ty]);
    emit(&mut declarations, OP_TYPE_BOOL, &[bool_ty]);
    emit(&mut declarations, OP_TYPE_INT, &[u32_ty, 32, 0]);
    emit(&mut declarations, OP_TYPE_FLOAT, &[f32_ty, 32]);
    emit(&mut declarations, OP_TYPE_VECTOR, &[uvec3_ty, u32_ty, 3]);
    emit(
        &mut declarations,
        OP_TYPE_RUNTIME_ARRAY,
        &[runtime_array_ty, u32_ty],
    );
    emit(
        &mut declarations,
        OP_TYPE_STRUCT,
        &[output_struct_ty, runtime_array_ty],
    );
    emit(
        &mut declarations,
        OP_TYPE_POINTER,
        &[ptr_input_uvec3_ty, STORAGE_CLASS_INPUT, uvec3_ty],
    );
    emit(
        &mut declarations,
        OP_TYPE_POINTER,
        &[
            ptr_storage_struct_ty,
            STORAGE_CLASS_STORAGE_BUFFER,
            output_struct_ty,
        ],
    );
    emit(
        &mut declarations,
        OP_TYPE_POINTER,
        &[ptr_storage_u32_ty, STORAGE_CLASS_STORAGE_BUFFER, u32_ty],
    );
    emit(&mut declarations, OP_TYPE_FUNCTION, &[function_ty, void_ty]);

    let mut global_variables = Vec::new();
    emit(
        &mut global_variables,
        OP_VARIABLE,
        &[ptr_input_uvec3_ty, global_id, STORAGE_CLASS_INPUT],
    );
    emit(
        &mut global_variables,
        OP_VARIABLE,
        &[
            ptr_storage_struct_ty,
            output_buffer,
            STORAGE_CLASS_STORAGE_BUFFER,
        ],
    );

    for (bits, id) in constants {
        emit(&mut declarations, OP_CONSTANT, &[u32_ty, id, bits]);
    }

    let mut words = vec![MAGIC, VERSION_1_3, 0, ids.bound(), 0];
    words.extend(capabilities);
    words.extend(extended_instruction_imports);
    words.extend(memory_model);
    words.extend(entry);
    words.extend(annotations);
    words.extend(declarations);
    words.extend(global_variables);
    words.extend(function);
    Ok(words)
}

#[derive(Clone, Copy)]
struct Diamond {
    merge: usize,
    branch_on_zero: bool,
}

fn validate_control_flow(program: &ir::Program) -> Result<Option<Diamond>, ShaderError> {
    if program.blocks.iter().any(|block| !block.phis.is_empty()) {
        return Err(unsupported("phi nodes"));
    }
    if program.blocks.len() == 1 && program.blocks[0].exit == Exit::End {
        return Ok(None);
    }
    if program.blocks.len() != 4
        || program.blocks[0].exit
            != (Exit::Branch {
                taken: 1,
                not_taken: 2,
            })
        || program.blocks[1].exit != Exit::Jump(3)
        || program.blocks[2].exit != Exit::Jump(3)
        || program.blocks[3].exit != Exit::End
        || !program.blocks[1].insts.is_empty()
        || !program.blocks[2].insts.is_empty()
    {
        return Err(unsupported("CFG must be one four-block selection diamond"));
    }
    let branch = program.blocks[0]
        .insts
        .last()
        .ok_or_else(|| unsupported("branch without an SCC instruction"))?;
    let branch_on_zero = match branch.name() {
        "s_cbranch_scc0" => true,
        "s_cbranch_scc1" => false,
        _ => return Err(unsupported("branch must test SCC")),
    };
    if branch.read(Reg::Scc).is_none() {
        return Err(unsupported("branch without SCC read"));
    }
    Ok(Some(Diamond {
        merge: 3,
        branch_on_zero,
    }))
}

fn lower_valu(
    instruction: &ir::Inst,
    fields: &crate::gfx10::Valu,
    values: &mut HashMap<Value, u32>,
    ids: &mut Ids,
    constants: &mut HashMap<u32, u32>,
    function: &mut Vec<u32>,
    u32_ty: u32,
    f32_ty: u32,
    glsl_ext_inst_set_id: u32,
) -> Result<(), ShaderError> {
    let name = instruction.name();
    if fields.neg != 0
        || fields.abs != 0
        || fields.neg_hi != 0
        || fields.clamp
        || fields.omod != 0
        || fields.sdwa.is_some()
        || fields.dpp.is_some()
    {
        return Err(unsupported("VALU modifiers"));
    }
    let output = one_write(instruction)?;
    if name == "v_mov_b32" {
        if fields.src.len() != 1 {
            return Err(unsupported("move operand count"));
        }
        let source = source_id(
            fields.src[0],
            instruction,
            values,
            ids,
            constants,
            function,
            u32_ty,
        )?;
        values.insert(output, source);
        return Ok(());
    }

    if name == "v_not_b32" {
        if fields.src.len() != 1 {
            return Err(unsupported("not operand count"));
        }
        let source = source_id(
            fields.src[0],
            instruction,
            values,
            ids,
            constants,
            function,
            u32_ty,
        )?;
        let result = ids.next();
        emit(function, OP_BITWISE_NOT, &[u32_ty, result, source]);
        values.insert(output, result);
        return Ok(());
    }

    if name == "v_xnor_b32" {
        if fields.src.len() != 2 {
            return Err(unsupported("xnor operand count"));
        }
        let lhs = source_id(
            fields.src[0],
            instruction,
            values,
            ids,
            constants,
            function,
            u32_ty,
        )?;
        let rhs = source_id(
            fields.src[1],
            instruction,
            values,
            ids,
            constants,
            function,
            u32_ty,
        )?;
        let xor_result = ids.next();
        emit(function, OP_BITWISE_XOR, &[u32_ty, xor_result, lhs, rhs]);
        let result = ids.next();
        emit(function, OP_BITWISE_NOT, &[u32_ty, result, xor_result]);
        values.insert(output, result);
        return Ok(());
    }

    let (opcode, result_type, source_type, reverse_operands, ext_inst) = match name {
        "v_add_f32" => (OP_FADD, f32_ty, f32_ty, false, None),
        "v_sub_f32" => (OP_FSUB, f32_ty, f32_ty, false, None),
        "v_mul_f32" => (OP_FMUL, f32_ty, f32_ty, false, None),
        "v_min_f32" => (0, f32_ty, f32_ty, false, Some(37)),
        "v_max_f32" => (0, f32_ty, f32_ty, false, Some(40)),
        "v_add_u32" | "v_add_nc_u32" => (OP_IADD, u32_ty, u32_ty, false, None),
        "v_sub_nc_u32" => (OP_ISUB, u32_ty, u32_ty, false, None),
        "v_subrev_nc_u32" => (OP_ISUB, u32_ty, u32_ty, true, None),
        "v_mul_lo_u32" => (OP_IMUL, u32_ty, u32_ty, false, None),
        "v_min_i32" => (0, u32_ty, u32_ty, false, Some(39)),
        "v_max_i32" => (0, u32_ty, u32_ty, false, Some(42)),
        "v_min_u32" => (0, u32_ty, u32_ty, false, Some(38)),
        "v_max_u32" => (0, u32_ty, u32_ty, false, Some(41)),
        "v_and_b32" => (OP_BITWISE_AND, u32_ty, u32_ty, false, None),
        "v_or_b32" => (OP_BITWISE_OR, u32_ty, u32_ty, false, None),
        "v_xor_b32" => (OP_BITWISE_XOR, u32_ty, u32_ty, false, None),
        "v_lshrrev_b32" => (OP_SHIFT_RIGHT_LOGICAL, u32_ty, u32_ty, true, None),
        "v_ashrrev_i32" => (OP_SHIFT_RIGHT_ARITHMETIC, u32_ty, u32_ty, true, None),
        "v_lshlrev_b32" => (OP_SHIFT_LEFT_LOGICAL, u32_ty, u32_ty, true, None),
        _ => return Err(unsupported("GFX10 opcode")),
    };
    if fields.src.len() != 2 {
        return Err(unsupported("binary ALU operand count"));
    }
    let lhs = source_id(
        fields.src[0],
        instruction,
        values,
        ids,
        constants,
        function,
        u32_ty,
    )?;
    let rhs = source_id(
        fields.src[1],
        instruction,
        values,
        ids,
        constants,
        function,
        u32_ty,
    )?;
    let (lhs, rhs) = if source_type == f32_ty {
        (
            bitcast(ids, function, f32_ty, lhs),
            bitcast(ids, function, f32_ty, rhs),
        )
    } else {
        (lhs, rhs)
    };
    let raw_result = ids.next();
    let (lhs, rhs) = if reverse_operands {
        (rhs, lhs)
    } else {
        (lhs, rhs)
    };
    if let Some(ext_inst) = ext_inst {
        emit(
            function,
            OP_EXT_INST,
            &[
                result_type,
                raw_result,
                glsl_ext_inst_set_id,
                ext_inst,
                lhs,
                rhs,
            ],
        );
    } else {
        emit(function, opcode, &[result_type, raw_result, lhs, rhs]);
    }
    let stored_result = if result_type == f32_ty {
        bitcast(ids, function, u32_ty, raw_result)
    } else {
        raw_result
    };
    values.insert(output, stored_result);
    Ok(())
}

fn lower_compare(
    instruction: &ir::Inst,
    sources: &[Operand],
    values: &mut HashMap<Value, u32>,
    ids: &mut Ids,
    constants: &mut HashMap<u32, u32>,
    function: &mut Vec<u32>,
    u32_ty: u32,
    bool_ty: u32,
) -> Result<(), ShaderError> {
    let opcode = match instruction.name() {
        "s_cmp_eq_u32" | "s_cmp_eq_i32" => OP_I_EQUAL,
        "s_cmp_lg_u32" | "s_cmp_lg_i32" => OP_I_NOT_EQUAL,
        "s_cmp_gt_u32" => OP_U_GREATER_THAN,
        "s_cmp_gt_i32" => OP_S_GREATER_THAN,
        "s_cmp_ge_u32" => OP_U_GREATER_THAN_EQUAL,
        "s_cmp_ge_i32" => OP_S_GREATER_THAN_EQUAL,
        "s_cmp_lt_u32" => OP_U_LESS_THAN,
        "s_cmp_lt_i32" => OP_S_LESS_THAN,
        "s_cmp_le_u32" => OP_U_LESS_THAN_EQUAL,
        "s_cmp_le_i32" => OP_S_LESS_THAN_EQUAL,
        _ => return Err(unsupported("scalar comparison opcode")),
    };
    if sources.len() != 2 {
        return Err(unsupported("scalar comparison operand count"));
    }
    let output = one_write(instruction)?;
    if instruction.writes[0].0 != Reg::Scc {
        return Err(unsupported("scalar comparison result is not SCC"));
    }
    let lhs = source_id(
        sources[0],
        instruction,
        values,
        ids,
        constants,
        function,
        u32_ty,
    )?;
    let rhs = source_id(
        sources[1],
        instruction,
        values,
        ids,
        constants,
        function,
        u32_ty,
    )?;
    let result = ids.next();
    emit(function, opcode, &[bool_ty, result, lhs, rhs]);
    values.insert(output, result);
    Ok(())
}

fn one_write(instruction: &ir::Inst) -> Result<Value, ShaderError> {
    if instruction.writes.len() != 1 {
        return Err(unsupported("instruction must write one result"));
    }
    Ok(instruction.writes[0].1)
}

fn source_id(
    source: Operand,
    instruction: &ir::Inst,
    values: &HashMap<Value, u32>,
    ids: &mut Ids,
    constants: &mut HashMap<u32, u32>,
    function: &mut Vec<u32>,
    u32_ty: u32,
) -> Result<u32, ShaderError> {
    match source {
        Operand::Literal(bits) => Ok(constant(ids, constants, function, u32_ty, bits)),
        Operand::Const(code) => {
            let bits = inline_constant(code).ok_or_else(|| unsupported("inline constant"))?;
            Ok(constant(ids, constants, function, u32_ty, bits))
        }
        Operand::Vector { reg, .. } => {
            let value = instruction
                .reads
                .iter()
                .find_map(|(read_reg, value)| (*read_reg == Reg::V(reg)).then_some(*value))
                .ok_or_else(|| unsupported("vector source without SSA value"))?;
            values
                .get(&value)
                .copied()
                .ok_or_else(|| unsupported("use before definition"))
        }
        Operand::Scalar { code, .. } => {
            let value = instruction
                .reads
                .iter()
                .find_map(|(read_reg, value)| (*read_reg == Reg::S(code)).then_some(*value))
                .ok_or_else(|| unsupported("scalar source without SSA value"))?;
            values
                .get(&value)
                .copied()
                .ok_or_else(|| unsupported("use before definition"))
        }
        Operand::Attr { .. } => Err(unsupported("attribute source")),
    }
}

fn inline_constant(code: u8) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code - 128)),
        193..=208 => Some(u32::from((i32::from(code) - 209) as u32)),
        240 => Some(0.5f32.to_bits()),
        241 => Some((-0.5f32).to_bits()),
        242 => Some(1.0f32.to_bits()),
        243 => Some((-1.0f32).to_bits()),
        244 => Some(2.0f32.to_bits()),
        245 => Some((-2.0f32).to_bits()),
        246 => Some(4.0f32.to_bits()),
        247 => Some((-4.0f32).to_bits()),
        248 => Some((1.0f32 / std::f32::consts::TAU).to_bits()),
        _ => None,
    }
}

fn constant(
    ids: &mut Ids,
    constants: &mut HashMap<u32, u32>,
    _function: &mut Vec<u32>,
    _u32_ty: u32,
    bits: u32,
) -> u32 {
    *constants.entry(bits).or_insert_with(|| ids.next())
}

fn bitcast(ids: &mut Ids, function: &mut Vec<u32>, result_type: u32, value: u32) -> u32 {
    let result = ids.next();
    emit(function, OP_BITCAST, &[result_type, result, value]);
    result
}

fn emit(section: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    section.push(
        (u32::try_from(operands.len() + 1).expect("instruction is short") << 16)
            | u32::from(opcode),
    );
    section.extend_from_slice(operands);
}

fn unsupported(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}

#[derive(Default)]
struct Ids(u32);

impl Ids {
    fn next(&mut self) -> u32 {
        self.0 += 1;
        self.0
    }

    fn bound(&self) -> u32 {
        self.0 + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10::{Encoding, Fields, Instruction, Valu};

    fn mov_b32(dst: u8, value: u32, output: u32) -> ir::Inst {
        ir::Inst {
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

    #[test]
    fn emits_float_alu_and_storage_buffer_store() {
        let program = ir::Program {
            wave64: false,
            vgprs: 3,
            blocks: vec![ir::Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![
                    mov_b32(0, 1.0f32.to_bits(), 1),
                    mov_b32(1, 2.0f32.to_bits(), 2),
                    ir::Inst {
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

        let words = emit_compute(&program, Value(3), [64, 1, 1]).unwrap();
        assert_eq!(words[0], MAGIC);
        assert_eq!(words[1], VERSION_1_3);
        assert!(contains_opcode(&words, OP_FADD));
        assert!(contains_opcode(&words, OP_STORE));
    }

    #[test]
    fn rejects_programs_outside_initial_subset() {
        let program = ir::Program {
            wave64: false,
            vgprs: 1,
            blocks: vec![ir::Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::End,
            }],
            inputs: vec![(Reg::V(0), Value(0))],
        };
        assert!(matches!(
            emit_compute(&program, Value(0), [1, 1, 1]),
            Err(ShaderError::Unsupported {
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
}
