use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct ElementPair {
    pub first: CudaDeviceRegion,
    pub second: CudaDeviceRegion,
    pub element_count: NonZeroU32,
    pub output: CudaDeviceRegion,
}

impl ElementPair {
    pub(crate) fn validate(
        &self,
        [first_argument, second_argument, output_argument]: [KernelBufferArgument; 3],
    ) -> Result<(), CudaKernelsError> {
        let &Self {
            first,
            second,
            element_count,
            output,
        } = self;
        let byte_count = checked_region_byte_count(&[element_count.get()], size_of::<u16>());

        [
            BufferRequirement {
                argument: first_argument,
                allocation: first,
                required_byte_count: byte_count,
            },
            BufferRequirement {
                argument: second_argument,
                allocation: second,
                required_byte_count: byte_count,
            },
            BufferRequirement {
                argument: output_argument,
                allocation: output,
                required_byte_count: byte_count,
            },
        ]
        .into_iter()
        .try_for_each(BufferRequirement::ensure_held)
    }
}
