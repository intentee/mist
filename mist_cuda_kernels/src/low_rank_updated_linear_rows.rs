use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::linear_rows::LinearRows;

#[derive(Clone, Copy, Debug)]
pub struct LowRankUpdatedLinearRows<TCount = NonZeroU32> {
    pub linear_rows: LinearRows<TCount>,
    pub low_rank_rows: CudaDeviceRegion,
    pub up_weight: CudaDeviceRegion,
    pub rank: NonZeroU32,
    pub scale: f64,
}

impl<TCount: CountExpression> LowRankUpdatedLinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> LowRankUpdatedLinearRows {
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

        fixed_shape
            .ensure_projection_grid(CudaKernel::LowRankUpdatedLinearRows)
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
