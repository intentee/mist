use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;

use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;

pub struct ProjectionGrid {
    pub kernel: CudaKernel,
    pub fixed_shape: FixedLaunchShape,
}

impl ProjectionGrid {
    pub(crate) const fn ensure_within_grid_limit(self) -> Result<(), CudaKernelsError> {
        let Self {
            kernel,
            fixed_shape: FixedLaunchShape { block_count_y, .. },
        } = self;

        if block_count_y <= MAX_GRID_BLOCK_COUNT_Y {
            Ok(())
        } else {
            Err(
                CudaKernelsError::ProjectionOutputColumnBlocksPastGridLimit {
                    kernel,
                    output_column_block_count: block_count_y,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            )
        }
    }
}
