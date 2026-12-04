use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::cholesky_block::CholeskyBlock;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FactorCholeskyDiagonalBlock {
    pub block: CholeskyBlock,
    pub failed_pivot_row: CudaDeviceRegion,
}

impl FactorCholeskyDiagonalBlock {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.block.validate().and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::FactorCholeskyDiagonalBlockFailedPivotRow,
                allocation: self.failed_pivot_row,
                required_byte_count: checked_region_byte_count(&[1], size_of::<u32>()),
            }
            .ensure_satisfied()
        })
    }
}
