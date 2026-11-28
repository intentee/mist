use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::fp8_e4m3_token_rows::Fp8E4m3TokenRows;
use crate::fp8_e4m3_weight::Fp8E4m3Weight;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct Fp8E4m3LinearRows<TCount = NonZeroU32> {
    pub input_rows: Fp8E4m3TokenRows,
    pub weight: Fp8E4m3Weight,
    pub row_count: TCount,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> Fp8E4m3LinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> Fp8E4m3LinearRows {
        let Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;

        Fp8E4m3LinearRows {
            input_rows,
            weight,
            row_count: row_count.resolve(counts),
            input_column_count,
            output_column_count,
            output_rows,
        }
    }
}

impl Fp8E4m3LinearRows {
    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let &Self {
            input_rows:
                Fp8E4m3TokenRows {
                    code_rows: input_code_rows,
                    token_scales,
                },
            weight:
                Fp8E4m3Weight {
                    code_rows: weight_code_rows,
                    output_channel_scales,
                },
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;

        fixed_shape
            .ensure_projection_grid(CudaKernel::Fp8E4m3LinearRows)
            .and_then(|()| {
                [
                    BufferRequirement {
                        argument: KernelBufferArgument::Fp8E4m3LinearRowsInputCodeRows,
                        allocation: input_code_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), input_column_count.get()],
                            size_of::<u8>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::Fp8E4m3LinearRowsTokenScales,
                        allocation: token_scales,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::Fp8E4m3LinearRowsWeightCodeRows,
                        allocation: weight_code_rows,
                        required_byte_count: checked_region_byte_count(
                            &[output_column_count.get(), input_column_count.get()],
                            size_of::<u8>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::Fp8E4m3LinearRowsOutputChannelScales,
                        allocation: output_channel_scales,
                        required_byte_count: checked_region_byte_count(
                            &[output_column_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::Fp8E4m3LinearRowsOutputRows,
                        allocation: output_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), output_column_count.get()],
                            size_of::<u16>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }
}
