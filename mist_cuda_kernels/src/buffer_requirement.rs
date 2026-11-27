use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct BufferRequirement {
    pub argument: KernelBufferArgument,
    pub allocation: CudaDeviceRegion,
    pub required_byte_count: Option<usize>,
}

impl BufferRequirement {
    pub(crate) fn ensure_satisfied(self) -> Result<(), CudaKernelsError> {
        let Self {
            argument: buffer,
            allocation:
                CudaDeviceRegion {
                    byte_count: allocation_byte_count,
                    ..
                },
            required_byte_count,
        } = self;

        required_byte_count
            .ok_or(CudaKernelsError::KernelBufferRequiredByteCountOverflow { buffer })
            .and_then(|required_byte_count| {
                (required_byte_count <= allocation_byte_count)
                    .then_some(())
                    .ok_or(CudaKernelsError::KernelBufferTooSmall {
                        buffer,
                        required_byte_count,
                        allocation_byte_count,
                    })
            })
    }
}
