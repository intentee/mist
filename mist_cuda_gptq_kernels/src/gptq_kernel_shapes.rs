#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GptqKernelShapes {
    pub cholesky_block_columns: u32,
    pub cholesky_panel_threads_per_block: u32,
    pub cholesky_trailing_tile_columns: u32,
    pub cholesky_trailing_threads_per_block: u32,
    pub gptq_sweep_threads_per_block: u32,
    pub gptq_pending_update_tile_side: u32,
    pub gptq_pending_update_threads_per_block: u32,
    pub round_doubles_threads_per_block: u32,
}
