use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::kernel_buffer_argument::KernelBufferArgument;

pub struct RmsNormVectorOperand {
    pub argument: KernelBufferArgument,
    pub region: CudaDeviceRegion,
    pub element_byte_count: usize,
}
