#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CalibrationKernelShapes {
    pub gram_tile_columns: u32,
    pub gram_threads_per_block: u32,
}
