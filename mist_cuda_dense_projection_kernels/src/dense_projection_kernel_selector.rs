use std::num::NonZeroU32;

use mist_cuda_projection_tile_shapes::mma_row_grid_tile::MmaRowGridTile;

use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::mma_large_call_row_grid_tiles::MmaLargeCallRowGridTiles;
use crate::mma_tall_tiles_call_rows::MmaTallTilesCallRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseProjectionKernelSelector {
    RowsAndRowTiles {
        rows_kernel: DenseProjectionKernel,
        row_tiles_kernel: DenseProjectionKernel,
    },
    MmaTiles {
        short_tiles_kernel: DenseProjectionKernel,
        tall_tiles_kernel: DenseProjectionKernel,
        row_grid_tiles_kernel: DenseProjectionKernel,
        row_grid_tile: MmaRowGridTile,
        large_call_row_grid_tiles: Option<&'static MmaLargeCallRowGridTiles>,
        tall_tiles_call_rows: MmaTallTilesCallRows,
    },
}

impl DenseProjectionKernelSelector {
    pub(crate) const fn kernel_with_most_output_column_blocks(self) -> DenseProjectionKernel {
        match self {
            Self::RowsAndRowTiles { rows_kernel, .. } => rows_kernel,
            Self::MmaTiles {
                short_tiles_kernel, ..
            } => short_tiles_kernel,
        }
    }

    pub(crate) const fn large_call_row_grid_tiles_for(
        self,
        input_column_count: NonZeroU32,
    ) -> Option<&'static MmaLargeCallRowGridTiles> {
        match self {
            Self::MmaTiles {
                large_call_row_grid_tiles: Some(large_call_row_grid_tiles),
                ..
            } if input_column_count.get() >= large_call_row_grid_tiles.min_input_columns => {
                Some(large_call_row_grid_tiles)
            }
            Self::RowsAndRowTiles { .. } | Self::MmaTiles { .. } => None,
        }
    }
}
