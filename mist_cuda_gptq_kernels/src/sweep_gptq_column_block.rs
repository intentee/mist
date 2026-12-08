use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_weight_quantization_grid::weight_element_format::WeightElementFormat;

use crate::cuda_gptq_kernels_error::CudaGptqKernelsError;
use crate::gptq_buffer_argument::GptqBufferArgument;
use crate::gptq_buffer_requirement::GptqBufferRequirement;
use crate::gptq_kernel::GptqKernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SweepGptqColumnBlock {
    pub hessian_upper_cholesky_factor: CudaDeviceRegion,
    pub column_count: NonZeroU32,
    pub row_count: NonZeroU32,
    pub block_start: u32,
    pub block_end: NonZeroU32,
    pub unswept_weights_and_swept_errors: CudaDeviceRegion,
    pub pending_updates: CudaDeviceRegion,
    pub group_scales: CudaDeviceRegion,
    pub scales_per_row: NonZeroU32,
    pub columns_per_scale: NonZeroU32,
    pub column_of_each_position: CudaDeviceRegion,
    pub codes: CudaDeviceRegion,
    pub element_format: WeightElementFormat,
}

impl SweepGptqColumnBlock {
    pub(crate) const fn kernel(&self) -> GptqKernel {
        match self.element_format {
            WeightElementFormat::E2m1 => GptqKernel::SweepGptqColumnBlockToNvfp4,
            WeightElementFormat::Fp8E4m3 => GptqKernel::SweepGptqColumnBlockToFp8E4m3,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaGptqKernelsError> {
        let &Self {
            hessian_upper_cholesky_factor,
            column_count,
            row_count,
            block_start,
            block_end,
            unswept_weights_and_swept_errors,
            pending_updates,
            group_scales,
            scales_per_row,
            columns_per_scale,
            column_of_each_position,
            codes,
            ..
        } = self;

        (block_start < block_end.get())
            .then_some(())
            .ok_or_else(|| CudaGptqKernelsError::SweepGptqColumnBlockEmpty {
                block_start,
                block_end: block_end.get(),
            })
            .and_then(|()| {
                (block_end <= column_count).then_some(()).ok_or_else(|| {
                    CudaGptqKernelsError::SweepGptqColumnBlockOutsideColumns {
                        block_start,
                        block_end: block_end.get(),
                        column_count: column_count.get(),
                    }
                })
            })
            .and_then(|()| {
                (column_count.get().div_ceil(columns_per_scale.get()) <= scales_per_row.get())
                    .then_some(())
                    .ok_or_else(|| {
                        CudaGptqKernelsError::SweepGptqColumnBlockScalesNotCoveringColumns {
                            column_count: column_count.get(),
                            scales_per_row: scales_per_row.get(),
                            columns_per_scale: columns_per_scale.get(),
                        }
                    })
            })
            .and_then(|()| {
                [
                    GptqBufferRequirement {
                        argument:
                            GptqBufferArgument::SweepGptqColumnBlockHessianUpperCholeskyFactor,
                        allocation: hessian_upper_cholesky_factor,
                        required_byte_count: checked_region_byte_count(
                            &[column_count.get(), column_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                    GptqBufferRequirement {
                        argument:
                            GptqBufferArgument::SweepGptqColumnBlockUnsweptWeightsAndSweptErrors,
                        allocation: unswept_weights_and_swept_errors,
                        required_byte_count: checked_region_byte_count(
                            &[column_count.get(), row_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                    GptqBufferRequirement {
                        argument: GptqBufferArgument::SweepGptqColumnBlockPendingUpdates,
                        allocation: pending_updates,
                        required_byte_count: checked_region_byte_count(
                            &[column_count.get(), row_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                    GptqBufferRequirement {
                        argument: GptqBufferArgument::SweepGptqColumnBlockGroupScales,
                        allocation: group_scales,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), scales_per_row.get()],
                            size_of::<f32>(),
                        ),
                    },
                    GptqBufferRequirement {
                        argument: GptqBufferArgument::SweepGptqColumnBlockColumnOfEachPosition,
                        allocation: column_of_each_position,
                        required_byte_count: checked_region_byte_count(
                            &[column_count.get()],
                            size_of::<u32>(),
                        ),
                    },
                    GptqBufferRequirement {
                        argument: GptqBufferArgument::SweepGptqColumnBlockCodes,
                        allocation: codes,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), column_count.get()],
                            size_of::<u8>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(GptqBufferRequirement::ensure_satisfied)
            })
    }
}
