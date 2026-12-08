use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_gptq_kernels_error::CudaGptqKernelsError;
use crate::gptq_buffer_argument::GptqBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct GptqBufferRequirement {
    pub argument: GptqBufferArgument,
    pub allocation: CudaDeviceRegion,
    pub required_byte_count: Option<usize>,
}

impl GptqBufferRequirement {
    pub(crate) fn ensure_satisfied(self) -> Result<(), CudaGptqKernelsError> {
        let Self {
            argument,
            allocation:
                CudaDeviceRegion {
                    byte_count: allocation_byte_count,
                    ..
                },
            required_byte_count,
        } = self;

        required_byte_count
            .ok_or(CudaGptqKernelsError::BufferRequiredByteCountOverflow { argument })
            .and_then(|required_byte_count| {
                (required_byte_count <= allocation_byte_count)
                    .then_some(())
                    .ok_or(CudaGptqKernelsError::BufferTooSmall {
                        argument,
                        required_byte_count,
                        allocation_byte_count,
                    })
            })
    }
}
