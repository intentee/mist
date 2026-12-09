use mist_cuda_projection_tile_shapes::mma_row_grid_tile::MmaRowGridTile;

use crate::cuda_kernel::CudaKernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MmaLargeCallRowGridTiles {
    pub kernel: CudaKernel,
    pub tile: MmaRowGridTile,
    pub min_call_rows: u32,
    pub min_input_columns: u32,
    pub min_tiles: u32,
}
