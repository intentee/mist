use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cholesky_block::CholeskyBlock;
use crate::cuda_gptq_kernels_error::CudaGptqKernelsError;
use crate::gptq_buffer_argument::GptqBufferArgument;
use crate::gptq_buffer_requirement::GptqBufferRequirement;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FactorCholeskyDiagonalBlock {
    pub block: CholeskyBlock,
    pub failed_pivot_row: CudaDeviceRegion,
}

impl FactorCholeskyDiagonalBlock {
    pub(crate) fn validate(&self) -> Result<(), CudaGptqKernelsError> {
        self.block.validate().and_then(|()| {
            GptqBufferRequirement {
                argument: GptqBufferArgument::FactorCholeskyDiagonalBlockFailedPivotRow,
                allocation: self.failed_pivot_row,
                required_byte_count: checked_region_byte_count(&[1], size_of::<u32>()),
            }
            .ensure_satisfied()
        })
    }
}
