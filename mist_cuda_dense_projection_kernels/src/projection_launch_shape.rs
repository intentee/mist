use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_projection_tile_shapes::constants::MMA_CHAIN_SEGMENT_COUNT;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;

use crate::constants::MMA_TALL_TILES_MAX_CALL_ROWS;
use crate::constants::PROJECTION_ROWS_KERNEL_MAX_ROWS_TIMES_ROW_TILE_COLUMN_BLOCKS;
use crate::constants::PROJECTION_ROWS_KERNEL_WARPS;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernel_selector::DenseProjectionKernelSelector;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::mma_large_call_row_grid_tiles::MmaLargeCallRowGridTiles;
use crate::mma_tall_tiles_call_rows::MmaTallTilesCallRows;

#[derive(Clone, Copy, Debug)]
pub struct ProjectionLaunchShape {
    pub kernels: DenseProjectionKernelSelector,
    pub fixed_shape: FixedLaunchShape,
}

impl ProjectionLaunchShape {
    pub(crate) const fn of_output_columns(
        kernels: DenseProjectionKernelSelector,
        output_column_count: NonZeroU32,
        row_tiling: RowTiling,
    ) -> Self {
        Self {
            kernels,
            fixed_shape: match kernels {
                DenseProjectionKernelSelector::RowsAndRowTiles { .. } => {
                    Self::rows_kernel_fixed_launch_shape(output_column_count, row_tiling)
                }
                DenseProjectionKernelSelector::MmaTiles { .. } => FixedLaunchShape {
                    row_tiling,
                    ..Self::chain_segment_fixed_launch_shape(output_column_count)
                },
            },
        }
    }

    pub(crate) const fn chain_segment_fixed_launch_shape(
        output_column_count: NonZeroU32,
    ) -> FixedLaunchShape {
        FixedLaunchShape {
            block_count_y: output_column_count
                .get()
                .div_ceil(PROJECTION_TILE.mma_output_columns_per_warp),
            threads_per_block: MMA_CHAIN_SEGMENT_COUNT
                .get()
                .saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn ensure_staging(self) -> Result<(), DenseProjectionKernelsError> {
        let Self {
            kernels,
            fixed_shape: FixedLaunchShape { row_tiling, .. },
        } = self;

        match (kernels, row_tiling) {
            (
                DenseProjectionKernelSelector::MmaTiles {
                    short_tiles_kernel, ..
                },
                RowTiling::Unavailable,
            ) => Err(DenseProjectionKernelsError::MmaOperandsNotVectorAligned {
                kernel: short_tiles_kernel,
            }),
            (DenseProjectionKernelSelector::MmaTiles { .. }, RowTiling::Available { .. })
            | (DenseProjectionKernelSelector::RowsAndRowTiles { .. }, _) => Ok(()),
        }
    }

    pub(crate) const fn planned_launch(
        self,
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        let Self {
            kernels,
            fixed_shape,
        } = self;

        match kernels {
            DenseProjectionKernelSelector::RowsAndRowTiles {
                rows_kernel,
                row_tiles_kernel,
            } => Self::planned_rows_or_row_tiles_launch(
                fixed_shape,
                row_count,
                rows_kernel,
                row_tiles_kernel,
            ),
            DenseProjectionKernelSelector::MmaTiles {
                short_tiles_kernel,
                tall_tiles_kernel,
                row_grid_tiles_kernel,
                row_grid_tile,
                tall_tiles_call_rows,
                ..
            } => {
                if row_count.get() <= PROJECTION_TILE.mma_short_tile_rows {
                    fixed_shape.planned_launch(short_tiles_kernel, 1)
                } else if row_count.get()
                    <= match tall_tiles_call_rows {
                        MmaTallTilesCallRows::UpToTallTileRows => {
                            PROJECTION_TILE.mma_tall_tile_rows
                        }
                        MmaTallTilesCallRows::UpToMaxCallRows => MMA_TALL_TILES_MAX_CALL_ROWS,
                    }
                {
                    fixed_shape.planned_launch(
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
                    tile.planned_launch(kernel, row_count, output_column_count)
                } else {
                    row_grid_tile.planned_launch(
                        row_grid_tiles_kernel,
                        row_count,
                        output_column_count,
                    )
                }
            }
        }
    }

    pub(crate) const fn rows_kernel_fixed_launch_shape(
        output_column_count: NonZeroU32,
        row_tiling: RowTiling,
    ) -> FixedLaunchShape {
        let max_output_columns_per_block = PROJECTION_ROWS_KERNEL_WARPS;
        let output_column_count = output_column_count.get();
        let output_columns_per_block = if output_column_count < max_output_columns_per_block {
            output_column_count
        } else {
            max_output_columns_per_block
        };

        FixedLaunchShape {
            block_count_y: output_column_count.div_ceil(output_columns_per_block),
            threads_per_block: output_columns_per_block.saturating_mul(THREADS_PER_WARP),
            row_tiling,
        }
    }

    const fn planned_rows_or_row_tiles_launch(
        fixed_shape: FixedLaunchShape,
        row_count: NonZeroU32,
        rows_kernel: DenseProjectionKernel,
        row_tiles_kernel: DenseProjectionKernel,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        match fixed_shape.row_tiling {
            RowTiling::Available { column_block_count }
                if row_count.get().saturating_mul(column_block_count)
                    > PROJECTION_ROWS_KERNEL_MAX_ROWS_TIMES_ROW_TILE_COLUMN_BLOCKS =>
            {
                PlannedKernelLaunch {
                    kernel: row_tiles_kernel,
                    shape: GridAndBlockDimensions {
                        block_count_x: row_count.get().div_ceil(PROJECTION_TILE.rows),
                        block_count_y: column_block_count,
                        threads_per_block: PROJECTION_TILE.warps.saturating_mul(THREADS_PER_WARP),
                    },
                }
            }
            RowTiling::Available { .. } | RowTiling::Unavailable => fixed_shape.planned_launch(
                rows_kernel,
                row_count
                    .get()
                    .div_ceil(PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;

    use super::ProjectionLaunchShape;
    use crate::constants::LINEAR_ROWS_KIND;
    use crate::dense_projection_kernel::DenseProjectionKernel;

    #[test]
    fn bf16_linear_calls_of_enough_rows_input_columns_and_tiles_run_on_large_tiles_staged_by_tma() {
        let kernels = LINEAR_ROWS_KIND.kernels;
        let kernel_of = |row_count: u32, input_column_count: u32, output_column_count: u32| {
            let output_column_count = NonZeroU32::new(output_column_count).unwrap();

            ProjectionLaunchShape {
                kernels,
                fixed_shape: ProjectionLaunchShape::of_output_columns(
                    kernels,
                    output_column_count,
                    RowTiling::Available {
                        column_block_count: 64,
                    },
                )
                .fixed_shape,
            }
            .planned_launch(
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
                DenseProjectionKernel::LinearMmaRowGridTiles,
                DenseProjectionKernel::LinearMmaRowGridTiles,
                DenseProjectionKernel::LinearMmaRowGridTiles,
                DenseProjectionKernel::LinearMmaLargeRowGridTilesStagedByTma
            ]
        );
    }
}
