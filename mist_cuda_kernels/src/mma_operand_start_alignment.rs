use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_start_sixteen_byte_alignment_check::BufferStartSixteenByteAlignmentCheck;

use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;

#[derive(Clone, Copy, Debug)]
pub struct MmaOperandStartAlignment<const OPERAND_COUNT: usize> {
    pub kernel: CudaKernel,
    pub operands: [CudaDeviceRegion; OPERAND_COUNT],
}

impl<const OPERAND_COUNT: usize> MmaOperandStartAlignment<OPERAND_COUNT> {
    pub(crate) fn ensure_starts_on_sixteen_byte_boundaries(self) -> Result<(), CudaKernelsError> {
        let Self { kernel, operands } = self;

        operands
            .into_iter()
            .all(|buffer| {
                BufferStartSixteenByteAlignmentCheck { buffer }.starts_on_sixteen_byte_boundary()
            })
            .then_some(())
            .ok_or(CudaKernelsError::MmaOperandsNotVectorAligned { kernel })
    }
}
