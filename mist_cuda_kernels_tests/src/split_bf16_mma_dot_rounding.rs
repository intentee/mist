#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitBf16MmaDotRounding {
    pub split_operands: u32,
    pub chained_instructions: u32,
    pub chain_additions: u32,
}
