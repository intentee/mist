use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;
use mist_cuda_projection_tile_shapes::projection_grid::ProjectionGrid;

use crate::constants::LINEAR_ROWS_KIND;
use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernel_selector::DenseProjectionKernelSelector;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::linear_rows::LinearRows;
use crate::projection_launch_shape::ProjectionLaunchShape;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowRankUpdatedLinearRows<TCount = NonZeroU32> {
    pub linear_rows: LinearRows<TCount>,
    pub low_rank_rows: CudaDeviceRegion,
    pub up_weight: CudaDeviceRegion,
    pub rank: NonZeroU32,
    pub scale: f64,
}

impl<TCount: CountExpression> LowRankUpdatedLinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> LowRankUpdatedLinearRows {
        let Self {
            linear_rows,
            low_rank_rows,
            up_weight,
            rank,
            scale,
        } = self;

        LowRankUpdatedLinearRows {
            linear_rows: linear_rows.resolve(counts),
            low_rank_rows,
            up_weight,
            rank,
            scale,
        }
    }
}

impl LowRankUpdatedLinearRows {
    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        let LinearRows {
            row_count,
            input_column_count,
            output_column_count,
            ..
        } = self.linear_rows;

        ProjectionLaunchShape {
            kernels: DenseProjectionKernelSelector::RowsAndRowTiles {
                rows_kernel: DenseProjectionKernel::LowRankUpdatedLinearRows,
                row_tiles_kernel: DenseProjectionKernel::LowRankUpdatedLinearRowTiles,
            },
            fixed_shape,
        }
        .planned_launch(row_count, input_column_count, output_column_count)
    }

    pub(crate) fn row_tiling(&self) -> RowTiling {
        let &Self {
            linear_rows,
            low_rank_rows,
            up_weight,
            rank,
            ..
        } = self;

        match linear_rows.row_tiling(LINEAR_ROWS_KIND) {
            RowTiling::Available { column_block_count }
                if RowBufferSixteenByteAccessCheck {
                    rows: low_rank_rows,
                    row_element_count: rank,
                    element_byte_count: size_of::<f32>(),
                }
                .admits_sixteen_byte_access()
                    && RowBufferSixteenByteAccessCheck {
                        rows: up_weight,
                        row_element_count: rank,
                        element_byte_count: size_of::<f32>(),
                    }
                    .admits_sixteen_byte_access() =>
            {
                RowTiling::Available { column_block_count }
            }
            RowTiling::Available { .. } | RowTiling::Unavailable => RowTiling::Unavailable,
        }
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        let &Self {
            linear_rows:
                LinearRows {
                    input_rows,
                    weight,
                    row_count,
                    input_column_count,
                    output_column_count,
                    output_rows,
                },
            low_rank_rows,
            up_weight,
            rank,
            ..
        } = self;

        let [
            row_count,
            input_column_count,
            output_column_count_value,
            rank,
        ] = [
            row_count.get(),
            input_column_count.get(),
            output_column_count.get(),
            rank.get(),
        ];

        ProjectionGrid {
            kernel: DenseProjectionKernel::LowRankUpdatedLinearRows,

            fixed_shape,
        }
        .ensure_within_grid_limit()
        .map_err(DenseProjectionKernelsError::LaunchOutsideTileShapes)
        .and_then(|()| {
            [
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::LowRankUpdatedLinearRowsInputRows,
                    allocation: input_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count, input_column_count],
                        size_of::<u16>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::LowRankUpdatedLinearRowsWeight,
                    allocation: weight,
                    required_byte_count: checked_region_byte_count(
                        &[output_column_count_value, input_column_count],
                        size_of::<u16>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::LowRankUpdatedLinearRowsLowRankRows,
                    allocation: low_rank_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count, rank],
                        size_of::<f32>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::LowRankUpdatedLinearRowsUpWeight,
                    allocation: up_weight,
                    required_byte_count: checked_region_byte_count(
                        &[output_column_count_value, rank],
                        size_of::<f32>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::LowRankUpdatedLinearRowsOutputRows,
                    allocation: output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count, output_column_count_value],
                        size_of::<u16>(),
                    ),
                },
            ]
            .into_iter()
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(DenseProjectionKernelsError::BufferArgumentRejected)
        })
    }
}

impl<TCount> WithoutBuffers for LowRankUpdatedLinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            linear_rows: self.linear_rows.without_buffers(),
            low_rank_rows: self.low_rank_rows.without_buffers(),
            up_weight: self.up_weight.without_buffers(),
            ..self
        }
    }
}
