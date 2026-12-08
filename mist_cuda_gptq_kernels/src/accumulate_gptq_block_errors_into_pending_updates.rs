use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::constants::GPTQ_KERNEL_SHAPES;
use crate::cuda_gptq_kernels_error::CudaGptqKernelsError;
use crate::gptq_buffer_argument::GptqBufferArgument;
use crate::gptq_buffer_requirement::GptqBufferRequirement;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AccumulateGptqBlockErrorsIntoPendingUpdates {
    pub hessian_upper_cholesky_factor: CudaDeviceRegion,
    pub column_count: NonZeroU32,
    pub row_count: NonZeroU32,
    pub block_start: NonZeroU32,
    pub block_end: NonZeroU32,
    pub unswept_weights_and_swept_errors: CudaDeviceRegion,
    pub pending_updates: CudaDeviceRegion,
}

impl AccumulateGptqBlockErrorsIntoPendingUpdates {
    pub(crate) const fn tile_count(&self) -> u32 {
        let tile_side = GPTQ_KERNEL_SHAPES.gptq_pending_update_tile_side;

        self.block_start
            .get()
            .div_ceil(tile_side)
            .saturating_mul(self.row_count.get().div_ceil(tile_side))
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
        } = self;

        (block_start < block_end)
            .then_some(())
            .ok_or_else(
                || CudaGptqKernelsError::AccumulateGptqBlockErrorsIntoPendingUpdatesBlockEmpty {
                    block_start: block_start.get(),
                    block_end: block_end.get(),
                },
            )
            .and_then(|()| {
                (block_end <= column_count).then_some(()).ok_or_else(|| {
                    CudaGptqKernelsError::AccumulateGptqBlockErrorsIntoPendingUpdatesBlockOutsideColumns {
                        block_start: block_start.get(),
                        block_end: block_end.get(),
                        column_count: column_count.get(),
                    }
                })
            })
            .and_then(|()| {
                [
                    GptqBufferRequirement {
                        argument: GptqBufferArgument::AccumulateGptqBlockErrorsIntoPendingUpdatesHessianUpperCholeskyFactor,
                        allocation: hessian_upper_cholesky_factor,
                        required_byte_count: checked_region_byte_count(
                            &[column_count.get(), column_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                    GptqBufferRequirement {
                        argument: GptqBufferArgument::AccumulateGptqBlockErrorsIntoPendingUpdatesUnsweptWeightsAndSweptErrors,
                        allocation: unswept_weights_and_swept_errors,
                        required_byte_count: checked_region_byte_count(
                            &[column_count.get(), row_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                    GptqBufferRequirement {
                        argument: GptqBufferArgument::AccumulateGptqBlockErrorsIntoPendingUpdatesPendingUpdates,
                        allocation: pending_updates,
                        required_byte_count: checked_region_byte_count(
                            &[column_count.get(), row_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(GptqBufferRequirement::ensure_satisfied)
            })
    }
}
