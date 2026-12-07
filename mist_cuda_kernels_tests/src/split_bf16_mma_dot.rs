#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitBf16MmaDot {
    pub split_operand_count: u32,
    pub instruction_count: u32,
    pub addition_count: u32,
}
