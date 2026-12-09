use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::constants::THREADS_PER_WARP;
use crate::constants::WARP_SCHEDULERS_PER_MULTIPROCESSOR;
use crate::grid_and_block_dimensions::GridAndBlockDimensions;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::row_tiling::RowTiling;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedLaunchShape {
    pub block_count_y: c_uint,
    pub threads_per_block: c_uint,
    pub row_tiling: RowTiling,
}

impl FixedLaunchShape {
    #[must_use]
    pub const fn block_per_row(column_count: NonZeroU32) -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: Self::capped_threads(column_count.get()),
            row_tiling: RowTiling::Unavailable,
        }
    }

    #[must_use]
    pub const fn block_per_row_in_whole_warps(column_count: NonZeroU32) -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: Self::capped_threads(column_count.get())
                .next_multiple_of(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    #[must_use]
    pub const fn blocks_of_one_warp_per_scheduler(thread_count: NonZeroU32) -> Self {
        let scheduler_threads = WARP_SCHEDULERS_PER_MULTIPROCESSOR.saturating_mul(THREADS_PER_WARP);
        let threads_per_block = if thread_count.get() < scheduler_threads {
            thread_count.get()
        } else {
            scheduler_threads
        };

        Self {
            block_count_y: thread_count.get().div_ceil(threads_per_block),
            threads_per_block,
            row_tiling: RowTiling::Unavailable,
        }
    }

    #[must_use]
    pub const fn elementwise() -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: MAX_THREADS_PER_BLOCK,
            row_tiling: RowTiling::Unavailable,
        }
    }

    #[must_use]
    pub const fn elementwise_blocks_of_one_warp_per_scheduler() -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: WARP_SCHEDULERS_PER_MULTIPROCESSOR.saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    #[must_use]
    pub const fn grid(block_count_y: NonZeroU32, threads_per_block: NonZeroU32) -> Self {
        Self {
            block_count_y: block_count_y.get(),
            threads_per_block: threads_per_block.get(),
            row_tiling: RowTiling::Unavailable,
        }
    }

    #[must_use]
    pub const fn single_warp_blocks() -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: THREADS_PER_WARP,
            row_tiling: RowTiling::Unavailable,
        }
    }

    #[must_use]
    pub const fn warp_per_row(rows_per_thread_block: NonZeroU32) -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: rows_per_thread_block.get().saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    #[must_use]
    pub const fn capped_threads(count: c_uint) -> c_uint {
        if count < MAX_THREADS_PER_BLOCK {
            count
        } else {
            MAX_THREADS_PER_BLOCK
        }
    }

    #[must_use]
    pub const fn planned_elementwise_launch<TKernel>(
        self,
        kernel: TKernel,
        element_count: NonZeroU32,
    ) -> PlannedKernelLaunch<TKernel> {
        self.planned_launch(kernel, element_count.get().div_ceil(self.threads_per_block))
    }

    #[must_use]
    pub const fn planned_launch<TKernel>(
        self,
        kernel: TKernel,
        block_count_x: c_uint,
    ) -> PlannedKernelLaunch<TKernel> {
        let Self {
            block_count_y,
            threads_per_block,
            ..
        } = self;

        PlannedKernelLaunch {
            kernel,
            shape: GridAndBlockDimensions {
                block_count_x,
                block_count_y,
                threads_per_block,
            },
        }
    }
}
