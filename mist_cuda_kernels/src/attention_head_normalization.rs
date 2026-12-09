use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionHeadNormalization {
    pub input_rows: CudaDeviceRegion,
    pub scale: CudaDeviceRegion,
    pub epsilon: f64,
    pub head_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl WithoutBuffers for AttentionHeadNormalization {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            scale: self.scale.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
