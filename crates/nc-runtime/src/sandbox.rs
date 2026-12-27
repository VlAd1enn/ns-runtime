//! Deterministic, in-process pure computation interpreter for bounded verification.
//!
//! Bytecode has no host-call, file, network, process, clock, random or mutable
//! external-state instructions. The only operands are immutable i64 and bool
//! values. Every program is decoded and structurally validated before execution;
//! all jumps are forward-only, even for unreachable instructions.
//!
//! **Not an OS sandbox.** This does not isolate native code, protect against a
//! compromised host process, or safely execute arbitrary scripts. The trusted
//! host chooses a resource ID, program and limits; model text is input data only.

use std::{error::Error, fmt};

use nc_sampling::{reasoning::Finish, verification::MAX_INTEGER_ANSWER_BYTES};

use crate::permissions::{Capability, PermissionError, ResourceId, Scope, TaskPermissions};

pub const MAX_PROGRAM_BYTES: usize = 4096;
pub const MAX_INSTRUCTIONS: usize = 512;
pub const MAX_STEPS: usize = 512;
pub const MAX_STACK: usize = 64;
pub const MAX_INPUTS: usize = 32;
pub const MAX_OUTPUTS: usize = 8;

/// Stable bytecode opcodes. Integer operands and absolute jump byte offsets
/// are little-endian. Unknown opcodes are errors, never extension/host calls.
pub mod opcode {
    pub const HALT: u8 = 0x00;
    pub const PUSH_I64: u8 = 0x01; // 8-byte i64
    pub const PUSH_BOOL: u8 = 0x02; // 1 byte, exactly 0 or 1
    pub const LOAD_INPUT: u8 = 0x03; // 1-byte index
    pub const DUP: u8 = 0x04;
    pub const DROP: u8 = 0x05;
    pub const ADD: u8 = 0x10;
    pub const SUB: u8 = 0x11;
    pub const MUL: u8 = 0x12;
    pub const DIV: u8 = 0x13;
    pub const REM: u8 = 0x14;
    pub const NEG: u8 = 0x15;
    pub const EQ: u8 = 0x20;
    pub const LT: u8 = 0x21;
    pub const LE: u8 = 0x22;
    pub const GT: u8 = 0x23;
    pub const GE: u8 = 0x24;
    pub const AND: u8 = 0x25;
    pub const OR: u8 = 0x26;
    pub const NOT: u8 = 0x27;
    pub const EMIT: u8 = 0x30;
    pub const JUMP: u8 = 0x40; // 2-byte absolute instruction byte offset
    pub const JUMP_IF_FALSE: u8 = 0x41; // pops bool, 2-byte absolute byte offset
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Value {
    Int(i64),
    Bool(bool),
}

/// Caller may narrow these limits, not exceed the hard interpreter bounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SandboxLimits {
    pub max_program_bytes: usize,
    pub max_instructions: usize,
    pub max_steps: usize,
    pub max_stack: usize,
    pub max_inputs: usize,
    pub max_outputs: usize,
}

impl Default for SandboxLimits {
    fn default() -> Self {
        Self {
            max_program_bytes: MAX_PROGRAM_BYTES,
            max_instructions: MAX_INSTRUCTIONS,
            max_steps: MAX_STEPS,
            max_stack: MAX_STACK,
            max_inputs: MAX_INPUTS,
            max_outputs: MAX_OUTPUTS,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SandboxResult {
    pub outputs: Vec<Value>,
    /// Instructions actually executed, including HALT.
    pub steps: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SandboxError {
    Permission(PermissionError),
    InvalidLimits,
    EmptyProgram,
    ProgramLimit,
    InstructionLimit,
    InputLimit,
    InvalidOpcode { offset: usize, opcode: u8 },
    TruncatedOperand { offset: usize },
    InvalidBoolean { offset: usize },
    InvalidInput { offset: usize, index: usize },
    InvalidJump { offset: usize, target: usize },
    MissingHalt,
    StepLimit,
    StackLimit { offset: usize },
    StackUnderflow { offset: usize },
    TypeMismatch { offset: usize },
    Overflow { offset: usize },
    DivideByZero { offset: usize },
    OutputLimit { offset: usize },
    NonEmptyStack { offset: usize },
    InvalidVerificationOutput,
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pure sandbox: {self:?}")
    }
}

impl Error for SandboxError {}

fn check_bounds(
    code: &[u8],
    input_count: usize,
    limits: SandboxLimits,
) -> Result<(), SandboxError> {
    if !(1..=MAX_PROGRAM_BYTES).contains(&limits.max_program_bytes)
        || !(1..=MAX_INSTRUCTIONS).contains(&limits.max_instructions)
        || !(1..=MAX_STEPS).contains(&limits.max_steps)
        || !(1..=MAX_STACK).contains(&limits.max_stack)
        || limits.max_inputs > MAX_INPUTS
        || !(1..=MAX_OUTPUTS).contains(&limits.max_outputs)
    {
        return Err(SandboxError::InvalidLimits);
    }
    if code.is_empty() {
        return Err(SandboxError::EmptyProgram);
    }
    if code.len() > limits.max_program_bytes {
        return Err(SandboxError::ProgramLimit);
    }
    if input_count > limits.max_inputs {
        return Err(SandboxError::InputLimit);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Ins {
    Halt,
    Push(Value),
    Load(usize),
    Dup,
    Drop,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Neg,
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Not,
    Emit,
    Jump(usize),
    JumpIfFalse(usize),
}

#[derive(Clone, Copy)]
struct Decoded {
    offset: usize,
    ins: Ins,
}

fn operand<const N: usize>(
    code: &[u8],
    cursor: &mut usize,
    offset: usize,
) -> Result<[u8; N], SandboxError> {
    let end = cursor
        .checked_add(N)
        .ok_or(SandboxError::TruncatedOperand { offset })?;
    let bytes = code
        .get(*cursor..end)
        .ok_or(SandboxError::TruncatedOperand { offset })?;
    let mut result = [0; N];
    result.copy_from_slice(bytes);
    *cursor = end;
    Ok(result)
}

fn decode(
    code: &[u8],
    input_count: usize,
    limits: SandboxLimits,
) -> Result<Vec<Decoded>, SandboxError> {
    use opcode::*;
    let mut ops = Vec::with_capacity(code.len().min(limits.max_instructions));
    let mut cursor = 0;
    while let Some(&op) = code.get(cursor) {
        if ops.len() == limits.max_instructions {
            return Err(SandboxError::InstructionLimit);
        }
        let offset = cursor;
        cursor += 1;
        let ins = match op {
            HALT => Ins::Halt,
            PUSH_I64 => Ins::Push(Value::Int(i64::from_le_bytes(operand(
                code,
                &mut cursor,
                offset,
            )?))),
            PUSH_BOOL => match operand::<1>(code, &mut cursor, offset)?[0] {
                0 => Ins::Push(Value::Bool(false)),
                1 => Ins::Push(Value::Bool(true)),
                _ => return Err(SandboxError::InvalidBoolean { offset }),
            },
            LOAD_INPUT => {
                let index = usize::from(operand::<1>(code, &mut cursor, offset)?[0]);
                if index >= input_count {
                    return Err(SandboxError::InvalidInput { offset, index });
                }
                Ins::Load(index)
            }
            DUP => Ins::Dup,
            DROP => Ins::Drop,
            ADD => Ins::Add,
            SUB => Ins::Sub,
            MUL => Ins::Mul,
            DIV => Ins::Div,
            REM => Ins::Rem,
            NEG => Ins::Neg,
            EQ => Ins::Eq,
            LT => Ins::Lt,
            LE => Ins::Le,
            GT => Ins::Gt,
            GE => Ins::Ge,
            AND => Ins::And,
            OR => Ins::Or,
            NOT => Ins::Not,
            EMIT => Ins::Emit,
            JUMP => Ins::Jump(usize::from(u16::from_le_bytes(operand(
                code,
                &mut cursor,
                offset,
            )?))),
            JUMP_IF_FALSE => Ins::JumpIfFalse(usize::from(u16::from_le_bytes(operand(
                code,
                &mut cursor,
                offset,
            )?))),
            _ => return Err(SandboxError::InvalidOpcode { offset, opcode: op }),
        };
        ops.push(Decoded { offset, ins });
    }
    if !matches!(ops.last(), Some(Decoded { ins: Ins::Halt, .. })) {
        return Err(SandboxError::MissingHalt);
    }
    // Resolve every jump to an instruction index, forbidding backward edges,
    // jumping into an operand, or jumping outside the program.
    for i in 0..ops.len() {
        let Decoded { offset, ins } = ops[i];
        let (target, conditional) = match ins {
            Ins::Jump(target) => (target, false),
            Ins::JumpIfFalse(target) => (target, true),
            _ => continue,
        };
        if target <= offset {
            return Err(SandboxError::InvalidJump { offset, target });
        }
        let index = ops
            .binary_search_by_key(&target, |entry| entry.offset)
            .map_err(|_| SandboxError::InvalidJump { offset, target })?;
        ops[i].ins = if conditional {
            Ins::JumpIfFalse(index)
        } else {
            Ins::Jump(index)
        };
    }
    Ok(ops)
}

fn pop(stack: &mut Vec<Value>, offset: usize) -> Result<Value, SandboxError> {
    stack.pop().ok_or(SandboxError::StackUnderflow { offset })
}

fn int(value: Value, offset: usize) -> Result<i64, SandboxError> {
    match value {
        Value::Int(value) => Ok(value),
        _ => Err(SandboxError::TypeMismatch { offset }),
    }
}

fn boolean(value: Value, offset: usize) -> Result<bool, SandboxError> {
    match value {
        Value::Bool(value) => Ok(value),
        _ => Err(SandboxError::TypeMismatch { offset }),
    }
}

fn push(
    stack: &mut Vec<Value>,
    value: Value,
    max: usize,
    offset: usize,
) -> Result<(), SandboxError> {
    if stack.len() == max {
        return Err(SandboxError::StackLimit { offset });
    }
    stack.push(value);
    Ok(())
}

fn evaluate(
    code: &[u8],
    inputs: &[Value],
    limits: SandboxLimits,
) -> Result<SandboxResult, SandboxError> {
    let ops = decode(code, inputs.len(), limits)?;
    let mut stack = Vec::with_capacity(limits.max_stack);
    let mut outputs = Vec::with_capacity(limits.max_outputs);
    let mut pc = 0;
    let mut steps = 0;
    while let Some(&Decoded { offset, ins }) = ops.get(pc) {
        if steps == limits.max_steps {
            return Err(SandboxError::StepLimit);
        }
        steps += 1;
        pc += 1;
        let value = match ins {
            Ins::Halt => {
                if !stack.is_empty() {
                    return Err(SandboxError::NonEmptyStack { offset });
                }
                return Ok(SandboxResult { outputs, steps });
            }
            Ins::Push(value) => value,
            Ins::Load(index) => *inputs
                .get(index)
                .ok_or(SandboxError::InvalidInput { offset, index })?,
            Ins::Dup => *stack
                .last()
                .ok_or(SandboxError::StackUnderflow { offset })?,
            Ins::Drop => {
                pop(&mut stack, offset)?;
                continue;
            }
            Ins::Neg => Value::Int(
                int(pop(&mut stack, offset)?, offset)?
                    .checked_neg()
                    .ok_or(SandboxError::Overflow { offset })?,
            ),
            Ins::Not => Value::Bool(!boolean(pop(&mut stack, offset)?, offset)?),
            Ins::Add
            | Ins::Sub
            | Ins::Mul
            | Ins::Div
            | Ins::Rem
            | Ins::Lt
            | Ins::Le
            | Ins::Gt
            | Ins::Ge => {
                let rhs = int(pop(&mut stack, offset)?, offset)?;
                let lhs = int(pop(&mut stack, offset)?, offset)?;
                if matches!(ins, Ins::Div | Ins::Rem) && rhs == 0 {
                    return Err(SandboxError::DivideByZero { offset });
                }
                match ins {
                    Ins::Add => Value::Int(
                        lhs.checked_add(rhs)
                            .ok_or(SandboxError::Overflow { offset })?,
                    ),
                    Ins::Sub => Value::Int(
                        lhs.checked_sub(rhs)
                            .ok_or(SandboxError::Overflow { offset })?,
                    ),
                    Ins::Mul => Value::Int(
                        lhs.checked_mul(rhs)
                            .ok_or(SandboxError::Overflow { offset })?,
                    ),
                    Ins::Div => Value::Int(
                        lhs.checked_div(rhs)
                            .ok_or(SandboxError::Overflow { offset })?,
                    ),
                    Ins::Rem => Value::Int(
                        lhs.checked_rem(rhs)
                            .ok_or(SandboxError::Overflow { offset })?,
                    ),
                    Ins::Lt => Value::Bool(lhs < rhs),
                    Ins::Le => Value::Bool(lhs <= rhs),
                    Ins::Gt => Value::Bool(lhs > rhs),
                    Ins::Ge => Value::Bool(lhs >= rhs),
                    _ => {
                        return Err(SandboxError::InvalidOpcode {
                            offset,
                            opcode: code[offset],
                        });
                    }
                }
            }
            Ins::Eq => {
                let rhs = pop(&mut stack, offset)?;
                let lhs = pop(&mut stack, offset)?;
                match (lhs, rhs) {
                    (Value::Int(lhs), Value::Int(rhs)) => Value::Bool(lhs == rhs),
                    (Value::Bool(lhs), Value::Bool(rhs)) => Value::Bool(lhs == rhs),
                    _ => return Err(SandboxError::TypeMismatch { offset }),
                }
            }
            Ins::And | Ins::Or => {
                let rhs = boolean(pop(&mut stack, offset)?, offset)?;
                let lhs = boolean(pop(&mut stack, offset)?, offset)?;
                Value::Bool(if ins == Ins::And {
                    lhs && rhs
                } else {
                    lhs || rhs
                })
            }
            Ins::Emit => {
                if outputs.len() == limits.max_outputs {
                    return Err(SandboxError::OutputLimit { offset });
                }
                outputs.push(pop(&mut stack, offset)?);
                continue;
            }
            Ins::Jump(index) => {
                pc = index;
                continue;
            }
            Ins::JumpIfFalse(index) => {
                if !boolean(pop(&mut stack, offset)?, offset)? {
                    pc = index;
                }
                continue;
            }
        };
        push(&mut stack, value, limits.max_stack, offset)?;
    }
    Err(SandboxError::MissingHalt)
}

fn admitted<T>(
    permissions: &mut TaskPermissions,
    resource: ResourceId,
    code: &[u8],
    input_count: usize,
    limits: SandboxLimits,
    work: impl FnOnce() -> Result<T, SandboxError>,
) -> Result<T, SandboxError> {
    check_bounds(code, input_count, limits)?;
    // The host chooses this resource and budget. A fixed nominal allowance of
    // bytecode length plus declared step cap reserves both decoding and runtime
    // work; it is not a CPU-time measurement. Failed admitted work is charged.
    let units = (code.len() + limits.max_steps) as u64;
    permissions
        .invoke(
            Scope {
                capability: Capability::Verify,
                resource,
            },
            units,
            work,
        )
        .map_err(SandboxError::Permission)?
}

/// Execute bytecode only with an exact Verify grant for the host-chosen resource.
/// The program and inputs are immutable; failures expose no partially emitted
/// outputs. Only the permission reservation is mutable and is not refunded.
pub fn execute(
    permissions: &mut TaskPermissions,
    resource: ResourceId,
    code: &[u8],
    inputs: &[Value],
    limits: SandboxLimits,
) -> Result<SandboxResult, SandboxError> {
    admitted(permissions, resource, code, inputs.len(), limits, || {
        evaluate(code, inputs, limits)
    })
}

/// Verify one complete model-produced integer. The integer candidate is input
/// zero; the remaining inputs are trusted host constants. The bytecode itself
/// is selected by the host, never parsed from model output. Each admitted
/// attempt, even malformed/truncated, consumes the full declared allowance.
///
/// Only exactly one emitted bool is a valid verification result. A false bool,
/// malformed/overlong candidate, or missing EOS rejects the candidate; an
/// interpreter/permission error is propagated (never a successful verification).
pub fn verify_integer_candidate(
    permissions: &mut TaskPermissions,
    resource: ResourceId,
    code: &[u8],
    trusted_inputs: &[Value],
    limits: SandboxLimits,
    candidate: &str,
    finish: Finish,
) -> Result<bool, SandboxError> {
    let input_count = trusted_inputs
        .len()
        .checked_add(1)
        .ok_or(SandboxError::InputLimit)?;
    admitted(permissions, resource, code, input_count, limits, || {
        if finish != Finish::EndOfSequence || candidate.len() > MAX_INTEGER_ANSWER_BYTES {
            return Ok(false);
        }
        let text = candidate.trim_ascii();
        let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Ok(false);
        }
        let Ok(value) = text.parse::<i64>() else {
            return Ok(false);
        };
        let mut inputs = Vec::with_capacity(input_count);
        inputs.push(Value::Int(value));
        inputs.extend_from_slice(trusted_inputs);
        match evaluate(code, &inputs, limits)?.outputs.as_slice() {
            [Value::Bool(verified)] => Ok(*verified),
            _ => Err(SandboxError::InvalidVerificationOutput),
        }
    })
}
