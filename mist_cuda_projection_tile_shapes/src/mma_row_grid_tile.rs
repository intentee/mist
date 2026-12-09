use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MmaRowGridTile {
    pub rows: c_uint,
    pub columns: c_uint,
    pub warps: c_uint,
}

impl MmaRowGridTile {
    #[must_use]
    pub const fn planned_launch<TKernel>(
        self,
        kernel: TKernel,
        row_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> PlannedKernelLaunch<TKernel> {
        let Self {
            rows,
            columns,
            warps,
        } = self;

        PlannedKernelLaunch {
            kernel,
            shape: GridAndBlockDimensions {
                block_count_x: row_count.get().div_ceil(rows),
                block_count_y: output_column_count.get().div_ceil(columns),
                threads_per_block: warps.saturating_mul(THREADS_PER_WARP),
            },
        }
    }
}
