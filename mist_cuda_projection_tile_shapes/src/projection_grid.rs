use std::fmt::Debug;

use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;

use crate::projection_tile_shapes_error::ProjectionTileShapesError;

pub struct ProjectionGrid<TKernel> {
    pub kernel: TKernel,
    pub fixed_shape: FixedLaunchShape,
}

impl<TKernel: Copy + Debug> ProjectionGrid<TKernel> {
    /// # Errors
    ///
    /// Returns [`ProjectionTileShapesError::OutputColumnBlocksPastGridLimit`] when the grid has more output column blocks than its y dimension holds.
    pub const fn ensure_within_grid_limit(self) -> Result<(), ProjectionTileShapesError<TKernel>> {
        let Self {
            kernel,
            fixed_shape: FixedLaunchShape { block_count_y, .. },
        } = self;

        if block_count_y <= MAX_GRID_BLOCK_COUNT_Y {
            Ok(())
        } else {
            Err(ProjectionTileShapesError::OutputColumnBlocksPastGridLimit {
                kernel,
                output_column_block_count: block_count_y,
                max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
            })
        }
    }
}
