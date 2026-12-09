use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::LINEAR_ROWS_KERNEL;
use crate::constants::PROJECTION_TILE;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::linear_rows::LinearRows;
use crate::projection_grid::ProjectionGrid;
use crate::projection_kernels::ProjectionKernels;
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
    ) -> PlannedKernelLaunch<CudaKernel> {
        let LinearRows {
            row_count,
            input_column_count,
            output_column_count,
            ..
        } = self.linear_rows;

        ProjectionLaunchShape {
            kernels: ProjectionKernels::RowsAndRowTiles {
                rows_kernel: CudaKernel::LowRankUpdatedLinearRows,
                row_tiles_kernel: CudaKernel::LowRankUpdatedLinearRowTiles,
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

        match linear_rows.row_tiling(LINEAR_ROWS_KERNEL) {
            RowTiling::Available { column_block_count }
                if PROJECTION_TILE.admits_vector_loads(low_rank_rows, rank, size_of::<f32>())
                    && PROJECTION_TILE.admits_vector_loads(up_weight, rank, size_of::<f32>()) =>
            {
                RowTiling::Available { column_block_count }
            }
            RowTiling::Available { .. } | RowTiling::Unavailable => RowTiling::Unavailable,
        }
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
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
            kernel: CudaKernel::LowRankUpdatedLinearRows,

            fixed_shape,
        }
        .ensure_within_grid_limit()
        .and_then(|()| {
            [
                BufferRequirement {
                    argument: KernelBufferArgument::LowRankUpdatedLinearRowsInputRows,
                    allocation: input_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count, input_column_count],
                        size_of::<u16>(),
                    ),
                },
                BufferRequirement {
                    argument: KernelBufferArgument::LowRankUpdatedLinearRowsWeight,
                    allocation: weight,
                    required_byte_count: checked_region_byte_count(
                        &[output_column_count_value, input_column_count],
                        size_of::<u16>(),
                    ),
                },
                BufferRequirement {
                    argument: KernelBufferArgument::LowRankUpdatedLinearRowsLowRankRows,
                    allocation: low_rank_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count, rank],
                        size_of::<f32>(),
                    ),
                },
                BufferRequirement {
                    argument: KernelBufferArgument::LowRankUpdatedLinearRowsUpWeight,
                    allocation: up_weight,
                    required_byte_count: checked_region_byte_count(
                        &[output_column_count_value, rank],
                        size_of::<f32>(),
                    ),
                },
                BufferRequirement {
                    argument: KernelBufferArgument::LowRankUpdatedLinearRowsOutputRows,
                    allocation: output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count, output_column_count_value],
                        size_of::<u16>(),
                    ),
                },
            ]
            .into_iter()
            .try_for_each(BufferRequirement::ensure_satisfied)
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
