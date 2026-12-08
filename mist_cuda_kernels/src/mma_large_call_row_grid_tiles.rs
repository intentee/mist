use crate::cuda_kernel::CudaKernel;
use crate::mma_row_grid_tile::MmaRowGridTile;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MmaLargeCallRowGridTiles {
    pub kernel: CudaKernel,
    pub tile: MmaRowGridTile,
    pub min_call_rows: u32,
    pub min_input_columns: u32,
    pub min_tiles: u32,
}
