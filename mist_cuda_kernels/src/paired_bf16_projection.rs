use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PairedBf16Projection {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl WithoutBuffers for PairedBf16Projection {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
