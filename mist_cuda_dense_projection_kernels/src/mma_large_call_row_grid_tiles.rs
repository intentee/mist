use mist_cuda_projection_tile_shapes::mma_row_grid_tile::MmaRowGridTile;

use crate::dense_projection_kernel::DenseProjectionKernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MmaLargeCallRowGridTiles {
    pub kernel: DenseProjectionKernel,
    pub tile: MmaRowGridTile,
    pub min_call_rows: u32,
    pub min_input_columns: u32,
    pub min_tiles: u32,
}
