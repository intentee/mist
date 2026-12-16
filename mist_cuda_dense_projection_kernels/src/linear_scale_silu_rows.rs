use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;

use crate::constants::LINEAR_SCALE_SILU_REDUCE_THREADS;
use crate::constants::LINEAR_SCALE_SILU_ROWS_KIND;
use crate::constants::LINEAR_SCALE_SILU_SPLIT_K_FACTOR;
use crate::constants::LINEAR_SCALE_SILU_SPLIT_K_MAX_OUTPUT_COLUMNS;
use crate::constants::LINEAR_SCALE_SILU_SPLIT_K_MAX_ROWS;
use crate::constants::LINEAR_SCALE_SILU_SPLIT_K_MIN_INPUT_COLUMNS;
use crate::constants::LINEAR_SCALE_SILU_SPLIT_K_TALL_MAX_ROWS;
use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::linear_rows::LinearRows;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearScaleSiluRows {
    pub rows: LinearRows,
    pub pre_silu_scale: f32,
    pub split_k_partials: Option<CudaDeviceRegion>,
}

impl LinearScaleSiluRows {
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        self.rows.fixed_launch_shape(LINEAR_SCALE_SILU_ROWS_KIND)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        if self.uses_split_k() {
            if self.rows.row_count.get() <= LINEAR_SCALE_SILU_SPLIT_K_TALL_MAX_ROWS {
                let row_tiles = self
                    .rows
                    .row_count
                    .get()
                    .div_ceil(PROJECTION_TILE.mma_tall_tile_rows);
                let column_tiles = self
                    .rows
                    .output_column_count
                    .get()
                    .div_ceil(PROJECTION_TILE.mma_output_columns_per_warp);
                PlannedKernelLaunch {
                    kernel: DenseProjectionKernel::LinearMmaSplitKPartialTiles,
                    shape: GridAndBlockDimensions {
                        block_count_x: row_tiles.saturating_mul(LINEAR_SCALE_SILU_SPLIT_K_FACTOR),
                        block_count_y: column_tiles,
                        threads_per_block: THREADS_PER_WARP,
                    },
                }
            } else {
                let row_tiles = self
                    .rows
                    .row_count
                    .get()
                    .div_ceil(PROJECTION_TILE.mma_row_grid_tile.rows);
                let column_tiles = self
                    .rows
                    .output_column_count
                    .get()
                    .div_ceil(PROJECTION_TILE.mma_row_grid_tile.columns);
                PlannedKernelLaunch {
                    kernel: DenseProjectionKernel::LinearMmaSplitKRowGridPartialTiles,
                    shape: GridAndBlockDimensions {
                        block_count_x: row_tiles.saturating_mul(LINEAR_SCALE_SILU_SPLIT_K_FACTOR),
                        block_count_y: column_tiles,
                        threads_per_block: PROJECTION_TILE
                            .mma_row_grid_tile
                            .warps
                            .saturating_mul(THREADS_PER_WARP),
                    },
                }
            }
        } else {
            self.rows
                .planned_launch(LINEAR_SCALE_SILU_ROWS_KIND, fixed_shape)
        }
    }

    pub(crate) const fn reduce_planned_launch(&self) -> PlannedKernelLaunch<DenseProjectionKernel> {
        PlannedKernelLaunch {
            kernel: DenseProjectionKernel::ReduceScaleSiluSplitKRows,
            shape: GridAndBlockDimensions {
                block_count_x: self.rows.row_count.get(),
                block_count_y: self
                    .rows
                    .output_column_count
                    .get()
                    .div_ceil(LINEAR_SCALE_SILU_REDUCE_THREADS),
                threads_per_block: LINEAR_SCALE_SILU_REDUCE_THREADS,
            },
        }
    }

    pub(crate) const fn uses_split_k(&self) -> bool {
        self.split_k_partials.is_some()
            && self.rows.row_count.get() <= LINEAR_SCALE_SILU_SPLIT_K_MAX_ROWS
            && self.rows.output_column_count.get() <= LINEAR_SCALE_SILU_SPLIT_K_MAX_OUTPUT_COLUMNS
            && self.rows.input_column_count.get() >= LINEAR_SCALE_SILU_SPLIT_K_MIN_INPUT_COLUMNS
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.rows
            .validate_projection(LINEAR_SCALE_SILU_ROWS_KIND, fixed_shape)
            .and_then(|()| {
                if self.uses_split_k()
                    && let Some(partials) = self.split_k_partials
                {
                    BufferArgumentRequiredBytes {
                        argument: DenseProjectionBufferArgument::LinearScaleSiluRowsSplitKPartials,
                        allocation: partials,
                        required_byte_count: checked_region_byte_count(
                            &[
                                LINEAR_SCALE_SILU_SPLIT_K_FACTOR,
                                self.rows.row_count.get(),
                                self.rows.output_column_count.get(),
                            ],
                            size_of::<f32>(),
                        ),
                    }
                    .ensure_satisfied()
                    .map_err(DenseProjectionKernelsError::BufferArgumentRejected)
                } else {
                    Ok(())
                }
            })
    }
}
