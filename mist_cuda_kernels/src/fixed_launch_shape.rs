use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::constants::ATTENTION_TILING;
use crate::constants::CONVOLUTION_CHANNEL_BLOCK_THREADS;
use crate::constants::DELTA_RULE_CHUNK_TOKENS;
use crate::constants::DELTA_RULE_TILE_COLUMNS;
use crate::constants::DELTA_RULE_WARPS_PER_TILE;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::constants::MMA_CHAIN_SEGMENT_COUNT;
use crate::constants::PROJECTION_ROWS_KERNEL_MAX_ROWS_TIMES_ROW_TILE_COLUMN_BLOCKS;
use crate::constants::PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP;
use crate::constants::PROJECTION_ROWS_KERNEL_WARPS;
use crate::constants::PROJECTION_TILE;
use crate::constants::THREADS_PER_WARP;
use crate::constants::WARP_SCHEDULERS_PER_MULTIPROCESSOR;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::launch_shape::LaunchShape;
use crate::mma_large_call_row_grid_tiles::MmaLargeCallRowGridTiles;
use crate::mma_tall_tiles_call_rows::MmaTallTilesCallRows;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::projection_kernels::ProjectionKernels;
use crate::row_tiling::RowTiling;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedLaunchShape {
    pub block_count_y: c_uint,
    pub threads_per_block: c_uint,
    pub row_tiling: RowTiling,
}

impl FixedLaunchShape {
    pub(crate) fn attention_row_blocks_of_every_key_value_head(
        query_head_count: NonZeroU32,
        key_value_head_count: NonZeroU32,
    ) -> Self {
        Self {
            block_count_y: key_value_head_count.get().saturating_mul(
                ATTENTION_TILING.row_blocks_per_query_tile_and_key_value_head(
                    ATTENTION_TILING.query_tile_max_tokens,
                    query_head_count,
                    key_value_head_count,
                ),
            ),
            threads_per_block: ATTENTION_TILING.warps.saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn block_per_row(column_count: NonZeroU32) -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: Self::capped_threads(column_count.get()),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn block_per_row_in_whole_warps(column_count: NonZeroU32) -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: Self::capped_threads(column_count.get())
                .next_multiple_of(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn blocks_of_one_warp_per_scheduler(thread_count: NonZeroU32) -> Self {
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

    pub(crate) const fn convolution_channel_blocks(channel_count: NonZeroU32) -> Self {
        let channel_threads = if channel_count.get() < CONVOLUTION_CHANNEL_BLOCK_THREADS {
            channel_count.get()
        } else {
            CONVOLUTION_CHANNEL_BLOCK_THREADS
        };
        let threads_per_block = if channel_threads < THREADS_PER_WARP {
            THREADS_PER_WARP
        } else {
            channel_threads
        };

        Self {
            block_count_y: channel_count.get().div_ceil(threads_per_block),
            threads_per_block,
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn delta_rule_chunk_warps(query_key_head_count: NonZeroU32) -> Self {
        Self {
            block_count_y: query_key_head_count.get(),
            threads_per_block: DELTA_RULE_CHUNK_TOKENS
                .get()
                .saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn delta_rule_tiles(
        value_head_count: NonZeroU32,
        value_dimension: NonZeroU32,
    ) -> Self {
        Self {
            block_count_y: value_head_count.get().saturating_mul(
                value_dimension
                    .get()
                    .div_ceil(DELTA_RULE_TILE_COLUMNS.get()),
            ),
            threads_per_block: DELTA_RULE_WARPS_PER_TILE
                .get()
                .saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn elementwise() -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: MAX_THREADS_PER_BLOCK,
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn elementwise_blocks_of_one_warp_per_scheduler() -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: WARP_SCHEDULERS_PER_MULTIPROCESSOR.saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn grid(block_count_y: NonZeroU32, threads_per_block: NonZeroU32) -> Self {
        Self {
            block_count_y: block_count_y.get(),
            threads_per_block: threads_per_block.get(),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn nvfp4_expert_tile_projection(output_column_count: NonZeroU32) -> Self {
        Self {
            block_count_y: output_column_count.get().div_ceil(
                PROJECTION_TILE
                    .mma_output_columns_per_warp
                    .saturating_mul(PROJECTION_TILE.nvfp4_expert_tile_mma_warps),
            ),
            threads_per_block: PROJECTION_TILE
                .nvfp4_expert_tile_warps_with_staging
                .saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn of_projection(
        kernels: ProjectionKernels,
        output_column_count: NonZeroU32,
        row_tiling: RowTiling,
    ) -> Self {
        match kernels {
            ProjectionKernels::RowsAndRowTiles { .. } => {
                Self::projection(output_column_count, row_tiling)
            }
            ProjectionKernels::MmaTiles { .. } => Self {
                row_tiling,
                ..Self::warp_per_chain_segment_projection(output_column_count)
            },
        }
    }

    pub(crate) const fn projection(output_column_count: NonZeroU32, row_tiling: RowTiling) -> Self {
        let max_output_columns_per_block = PROJECTION_ROWS_KERNEL_WARPS;
        let output_column_count = output_column_count.get();
        let output_columns_per_block = if output_column_count < max_output_columns_per_block {
            output_column_count
        } else {
            max_output_columns_per_block
        };

        Self {
            block_count_y: output_column_count.div_ceil(output_columns_per_block),
            threads_per_block: output_columns_per_block.saturating_mul(THREADS_PER_WARP),
            row_tiling,
        }
    }

    pub(crate) const fn row_slices_filling_resident_threads_up_to_a_slice(
        column_count: NonZeroU32,
        slice_count: NonZeroU32,
        row_count: NonZeroU32,
        resident_thread_capacity: NonZeroU32,
    ) -> Self {
        let threads_covering_a_slice =
            Self::capped_threads(column_count.get().div_ceil(slice_count.get()))
                .next_multiple_of(THREADS_PER_WARP);
        let block_threads_filling_resident_threads = resident_thread_capacity
            .get()
            .div_ceil(
                row_count
                    .get()
                    .saturating_mul(slice_count.get())
                    .saturating_mul(THREADS_PER_WARP),
            )
            .saturating_mul(THREADS_PER_WARP);

        Self {
            block_count_y: slice_count.get(),
            threads_per_block: if block_threads_filling_resident_threads < threads_covering_a_slice
            {
                block_threads_filling_resident_threads
            } else {
                threads_covering_a_slice
            },
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn single_warp_blocks() -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: THREADS_PER_WARP,
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn thread_per_expert_tile_nvfp4_block_in_blocks_of_one_warp_per_scheduler(
        row_bytes: Nvfp4RowBytes,
    ) -> Self {
        let block_scale_byte_count = row_bytes.block_scale_byte_count();

        let threads_per_block = WARP_SCHEDULERS_PER_MULTIPROCESSOR.saturating_mul(THREADS_PER_WARP);

        Self {
            block_count_y: PROJECTION_TILE
                .nvfp4_expert_tile_rows
                .saturating_mul(block_scale_byte_count.get())
                .div_ceil(threads_per_block),
            threads_per_block,
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn warp_per_chain_segment_projection(output_column_count: NonZeroU32) -> Self {
        Self {
            block_count_y: output_column_count
                .get()
                .div_ceil(PROJECTION_TILE.mma_output_columns_per_warp),
            threads_per_block: MMA_CHAIN_SEGMENT_COUNT
                .get()
                .saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn warp_per_row(rows_per_thread_block: NonZeroU32) -> Self {
        Self {
            block_count_y: 1,
            threads_per_block: rows_per_thread_block.get().saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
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

    pub(crate) const fn ensure_projection_staging(
        self,
        kernels: ProjectionKernels,
    ) -> Result<(), CudaKernelsError> {
        match (kernels, self.row_tiling) {
            (
                ProjectionKernels::MmaTiles {
                    short_tiles_kernel, ..
                },
                RowTiling::Unavailable,
            ) => Err(CudaKernelsError::MmaOperandsNotVectorAligned {
                kernel: short_tiles_kernel,
            }),
            (ProjectionKernels::MmaTiles { .. }, RowTiling::Available { .. })
            | (ProjectionKernels::RowsAndRowTiles { .. }, _) => Ok(()),
        }
    }

    pub(crate) const fn planned_elementwise_launch(
        self,
        kernel: CudaKernel,
        element_count: NonZeroU32,
    ) -> PlannedKernelLaunch {
        self.planned_launch(kernel, element_count.get().div_ceil(self.threads_per_block))
    }

    pub(crate) const fn planned_launch(
        self,
        kernel: CudaKernel,
        block_count_x: c_uint,
    ) -> PlannedKernelLaunch {
        let Self {
            block_count_y,
            threads_per_block,
            ..
        } = self;

        PlannedKernelLaunch {
            kernel,
            shape: LaunchShape {
                block_count_x,
                block_count_y,
                threads_per_block,
            },
        }
    }

    pub(crate) const fn planned_projection_launch(
        self,
        kernels: ProjectionKernels,
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> PlannedKernelLaunch {
        match kernels {
            ProjectionKernels::RowsAndRowTiles {
                rows_kernel,
                row_tiles_kernel,
            } => self.planned_rows_or_row_tiles_launch(row_count, rows_kernel, row_tiles_kernel),
            ProjectionKernels::MmaTiles {
                short_tiles_kernel,
                tall_tiles_kernel,
                row_grid_tiles_kernel,
                row_grid_tile,
                tall_tiles_call_rows,
                ..
            } => {
                if row_count.get() <= PROJECTION_TILE.mma_short_tile_rows {
                    self.planned_launch(short_tiles_kernel, 1)
                } else if row_count.get()
                    <= match tall_tiles_call_rows {
                        MmaTallTilesCallRows::UpToTallTileRows => {
                            PROJECTION_TILE.mma_tall_tile_rows
                        }
                        MmaTallTilesCallRows::UpToMaxCallRows => {
                            PROJECTION_TILE.mma_tall_tiles_max_call_rows
                        }
                    }
                {
                    self.planned_launch(
                        tall_tiles_kernel,
                        row_count.get().div_ceil(PROJECTION_TILE.mma_tall_tile_rows),
                    )
                } else if let Some(&MmaLargeCallRowGridTiles {
                    kernel,
                    tile,
                    min_call_rows,
                    min_tiles,
                    ..
                }) = kernels.large_call_row_grid_tiles_for(input_column_count)
                    && row_count.get() >= min_call_rows
                    && row_count
                        .get()
                        .div_ceil(tile.rows)
                        .saturating_mul(output_column_count.get().div_ceil(tile.columns))
                        >= min_tiles
                {
                    PlannedKernelLaunch::of_row_grid_tiles(
                        kernel,
                        tile,
                        row_count,
                        output_column_count,
                    )
                } else {
                    PlannedKernelLaunch::of_row_grid_tiles(
                        row_grid_tiles_kernel,
                        row_grid_tile,
                        row_count,
                        output_column_count,
                    )
                }
            }
        }
    }

    pub(crate) const fn planned_projection_rows_launch(
        self,
        row_count: NonZeroU32,
        rows_kernel: CudaKernel,
    ) -> PlannedKernelLaunch {
        self.planned_launch(
            rows_kernel,
            row_count
                .get()
                .div_ceil(PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP),
        )
    }

    pub(crate) const fn planned_rows_or_row_tiles_launch(
        self,
        row_count: NonZeroU32,
        rows_kernel: CudaKernel,
        row_tiles_kernel: CudaKernel,
    ) -> PlannedKernelLaunch {
        match self.row_tiling {
            RowTiling::Available { column_block_count }
                if row_count.get().saturating_mul(column_block_count)
                    > PROJECTION_ROWS_KERNEL_MAX_ROWS_TIMES_ROW_TILE_COLUMN_BLOCKS =>
            {
                PlannedKernelLaunch {
                    kernel: row_tiles_kernel,
                    shape: LaunchShape {
                        block_count_x: row_count.get().div_ceil(PROJECTION_TILE.rows),
                        block_count_y: column_block_count,
                        threads_per_block: PROJECTION_TILE.warps.saturating_mul(THREADS_PER_WARP),
                    },
                }
            }
            RowTiling::Available { .. } | RowTiling::Unavailable => {
                self.planned_projection_rows_launch(row_count, rows_kernel)
            }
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

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::FixedLaunchShape;
    use crate::constants::LINEAR_ROWS_KERNEL;
    use crate::cuda_kernel::CudaKernel;
    use crate::row_tiling::RowTiling;

    #[test]
    fn bf16_linear_calls_of_enough_rows_input_columns_and_tiles_run_on_large_tiles_staged_by_tma() {
        let kernel_of = |row_count: u32, input_column_count: u32, output_column_count: u32| {
            let output_column_count = NonZeroU32::new(output_column_count).unwrap();

            FixedLaunchShape::of_projection(
                LINEAR_ROWS_KERNEL.kernels,
                output_column_count,
                RowTiling::Available {
                    column_block_count: 64,
                },
            )
            .planned_projection_launch(
                LINEAR_ROWS_KERNEL.kernels,
                NonZeroU32::new(row_count).unwrap(),
                NonZeroU32::new(input_column_count).unwrap(),
                output_column_count,
            )
            .kernel
        };

        assert_eq!(
            [
                kernel_of(1023, 2048, 2048),
                kernel_of(1024, 2040, 2048),
                kernel_of(1024, 2048, 1920),
                kernel_of(1024, 2048, 2048)
            ],
            [
                CudaKernel::LinearMmaRowGridTiles,
                CudaKernel::LinearMmaRowGridTiles,
                CudaKernel::LinearMmaRowGridTiles,
                CudaKernel::LinearMmaLargeRowGridTilesStagedByTma
            ]
        );
    }

    #[test]
    fn row_slice_blocks_hold_the_fewest_warps_that_fill_the_resident_threads_up_to_a_slice() {
        let threads_of_rows = |row_count: u32| {
            FixedLaunchShape::row_slices_filling_resident_threads_up_to_a_slice(
                NonZeroU32::new(248_320).unwrap(),
                NonZeroU32::new(64).unwrap(),
                NonZeroU32::new(row_count).unwrap(),
                NonZeroU32::new(261_120).unwrap(),
            )
            .threads_per_block
        };

        assert_eq!([1, 8, 32, 64].map(threads_of_rows), [1_024, 512, 128, 64]);
    }
}
