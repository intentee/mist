use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4ExpertWeights {
    pub packed_rows: CudaDeviceRegion,
    pub block_scale_rows: CudaDeviceRegion,
    pub accumulator_scales: CudaDeviceRegion,
    pub output_columns_per_accumulator_scale: NonZeroU32,
}

impl WithoutBuffers for Nvfp4ExpertWeights {
    fn without_buffers(self) -> Self {
        Self {
            packed_rows: self.packed_rows.without_buffers(),
            block_scale_rows: self.block_scale_rows.without_buffers(),
            accumulator_scales: self.accumulator_scales.without_buffers(),
            ..self
        }
    }
}
