use crate::pickle_instruction::PickleInstruction;

pub struct DecodedPickleInstruction {
    pub opcode: u8,
    pub offset: usize,
    pub instruction: PickleInstruction,
}
