use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::OFFLINE_QUANTIZATION_KERNEL_SHAPES;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CholeskyBlock {
    pub matrix: CudaDeviceRegion,
    pub column_count: NonZeroU32,
    pub block_start: u32,
    pub block_end: NonZeroU32,
}

impl CholeskyBlock {
    pub(crate) const fn trailing_column_count(&self) -> u32 {
        self.column_count.get().saturating_sub(self.block_end.get())
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            matrix,
            column_count,
            block_start,
            block_end,
        } = self;

        (block_start < block_end.get()
            && block_end <= column_count
            && block_end.get().saturating_sub(block_start)
                <= OFFLINE_QUANTIZATION_KERNEL_SHAPES.cholesky_block_columns)
            .then_some(())
            .ok_or_else(|| CudaKernelsError::CholeskyBlockOutsideMatrix {
                block_start,
                block_end: block_end.get(),
                column_count: column_count.get(),
                block_columns: OFFLINE_QUANTIZATION_KERNEL_SHAPES.cholesky_block_columns,
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::CholeskyBlockMatrix,
                    allocation: matrix,
                    required_byte_count: checked_region_byte_count(
                        &[column_count.get(), column_count.get()],
                        size_of::<f32>(),
                    ),
                }
                .ensure_satisfied()
            })
    }

    pub(crate) fn validate_with_trailing_columns(&self) -> Result<(), CudaKernelsError> {
        self.validate().and_then(|()| {
            (self.trailing_column_count() > 0)
                .then_some(())
                .ok_or_else(|| CudaKernelsError::CholeskyBlockWithoutTrailingColumns {
                    block_end: self.block_end.get(),
                })
        })
    }
}
