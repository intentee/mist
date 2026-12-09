use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::normalization_buffer_argument::NormalizationBufferArgument;

pub struct RmsNormVectorOperand {
    pub argument: NormalizationBufferArgument,
    pub region: CudaDeviceRegion,
    pub element_byte_count: usize,
}
