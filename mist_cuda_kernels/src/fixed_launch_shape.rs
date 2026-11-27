use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::constants::THREADS_PER_WARP;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::launch_shape::LaunchShape;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedLaunchShape {
    pub block_count_y: c_uint,
    pub threads_per_block: c_uint,
}

impl FixedLaunchShape {
    pub(crate) const fn capped_row(column_count: NonZeroU32) -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: Self::capped_threads(column_count.get()),
        }
    }

    pub(crate) const fn channel_blocks(channel_count: NonZeroU32) -> Self {
        let threads_per_block = Self::capped_threads(channel_count.get());

        Self {
            block_count_y: channel_count.get().div_ceil(threads_per_block),
            threads_per_block,
        }
    }

    pub(crate) const fn elementwise() -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: MAX_THREADS_PER_BLOCK,
        }
    }

    pub(crate) const fn grid(block_count_y: NonZeroU32, threads_per_block: NonZeroU32) -> Self {
        Self {
            block_count_y: block_count_y.get(),
            threads_per_block: threads_per_block.get(),
        }
    }

    pub(crate) const fn projection(output_column_count: NonZeroU32) -> Self {
        let max_output_columns_per_block = MAX_THREADS_PER_BLOCK / THREADS_PER_WARP;
        let output_column_count = output_column_count.get();
        let output_columns_per_block = if output_column_count < max_output_columns_per_block {
            output_column_count
        } else {
            max_output_columns_per_block
        };

        Self {
            block_count_y: output_column_count.div_ceil(output_columns_per_block),
            threads_per_block: output_columns_per_block.saturating_mul(THREADS_PER_WARP),
        }
    }

    pub(crate) const fn whole_warp_row(column_count: NonZeroU32) -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: Self::capped_threads(column_count.get())
                .next_multiple_of(THREADS_PER_WARP),
        }
    }

    pub(crate) const fn ensure_projection_grid(
        self,
        kernel: CudaKernel,
    ) -> Result<(), CudaKernelsError> {
        if self.block_count_y <= MAX_GRID_BLOCK_COUNT_Y {
            Ok(())
        } else {
            Err(
                CudaKernelsError::ProjectionOutputColumnBlocksPastGridLimit {
                    kernel,
                    output_column_block_count: self.block_count_y,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            )
        }
    }

    pub(crate) const fn with_block_count_x(self, block_count_x: c_uint) -> LaunchShape {
        let Self {
            block_count_y,
            threads_per_block,
        } = self;

        LaunchShape {
            block_count_x,
            block_count_y,
            threads_per_block,
        }
    }

    const fn capped_threads(count: c_uint) -> c_uint {
        if count < MAX_THREADS_PER_BLOCK {
            count
        } else {
            MAX_THREADS_PER_BLOCK
        }
    }
}
