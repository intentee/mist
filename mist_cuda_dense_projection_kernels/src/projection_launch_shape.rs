use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_projection_tile_shapes::constants::MMA_CHAIN_SEGMENT_COUNT;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;

use crate::constants::MMA_ROW_GRID_MIN_COLUMN_TILES_ABOVE_TALL;
use crate::constants::MMA_TALL_TILES_MAX_CALL_ROWS;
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
            (DenseProjectionKernelSelector::MmaTiles { .. }, RowTiling::Available { .. }) => Ok(()),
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
                        MmaTallTilesCallRows::TallTileRows => PROJECTION_TILE.mma_tall_tile_rows,
                        MmaTallTilesCallRows::MaxCallRowsWhenNarrow => {
                            if output_column_count.get().div_ceil(row_grid_tile.columns)
                                < MMA_ROW_GRID_MIN_COLUMN_TILES_ABOVE_TALL
                            {
                                MMA_TALL_TILES_MAX_CALL_ROWS
                            } else {
                                PROJECTION_TILE.mma_tall_tile_rows
                            }
                        }
                        MmaTallTilesCallRows::MaxCallRows => MMA_TALL_TILES_MAX_CALL_ROWS,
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
