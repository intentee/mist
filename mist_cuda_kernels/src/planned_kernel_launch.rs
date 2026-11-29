use std::num::NonZeroU32;

use crate::constants::PROJECTION_TILE;
use crate::constants::THREADS_PER_WARP;
use crate::cuda_kernel::CudaKernel;
use crate::launch_shape::LaunchShape;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedKernelLaunch {
    pub kernel: CudaKernel,
    pub shape: LaunchShape,
}

impl PlannedKernelLaunch {
    pub(crate) const fn of_row_grid_tiles(
        kernel: CudaKernel,
        row_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> Self {
        Self {
            kernel,
            shape: LaunchShape {
                block_count_x: row_count
                    .get()
                    .div_ceil(PROJECTION_TILE.mma_row_grid_tile_rows),
                block_count_y: output_column_count.get().div_ceil(
                    PROJECTION_TILE.mma_output_columns_per_warp.saturating_mul(
                        PROJECTION_TILE.mma_row_grid_tile_warps_along_output_columns,
                    ),
                ),
                threads_per_block: PROJECTION_TILE
                    .mma_row_grid_tile_warps_along_output_columns
                    .saturating_mul(PROJECTION_TILE.mma_row_grid_tile_warps_along_rows)
                    .saturating_mul(THREADS_PER_WARP),
            },
        }
    }
}
