use std::num::NonZeroU32;

use crate::constants::THREADS_PER_WARP;
use crate::cuda_kernel::CudaKernel;
use crate::launch_shape::LaunchShape;
use crate::mma_row_grid_tile::MmaRowGridTile;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedKernelLaunch {
    pub kernel: CudaKernel,
    pub shape: LaunchShape,
}

impl PlannedKernelLaunch {
    pub(crate) const fn of_row_grid_tiles(
        kernel: CudaKernel,
        MmaRowGridTile {
            rows,
            columns,
            warps,
        }: MmaRowGridTile,
        row_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> Self {
        Self {
            kernel,
            shape: LaunchShape {
                block_count_x: row_count.get().div_ceil(rows),
                block_count_y: output_column_count.get().div_ceil(columns),
                threads_per_block: warps.saturating_mul(THREADS_PER_WARP),
            },
        }
    }
}
