use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::without_buffers::WithoutBuffers;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fp8E4m3Weight {
    pub code_rows: CudaDeviceRegion,
    pub output_channel_scales: CudaDeviceRegion,
}

impl WithoutBuffers for Fp8E4m3Weight {
    fn without_buffers(self) -> Self {
        Self {
            code_rows: self.code_rows.without_buffers(),
            output_channel_scales: self.output_channel_scales.without_buffers(),
        }
    }
}
