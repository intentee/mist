use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct BufferRequirement<'allocation> {
    pub argument: KernelBufferArgument,
    pub allocation: &'allocation CudaDeviceRegion,
    pub required_byte_count: Option<usize>,
}
