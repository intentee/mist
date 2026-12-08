#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ColumnGramKernelShapes {
    pub tile_columns: u32,
    pub threads_per_block: u32,
}
