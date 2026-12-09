use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4QuantizedRows {
    pub packed_code_rows: CudaDeviceRegion,
    pub block_scale_rows: CudaDeviceRegion,
}

impl WithoutBuffers for Nvfp4QuantizedRows {
    fn without_buffers(self) -> Self {
        Self {
            packed_code_rows: self.packed_code_rows.without_buffers(),
            block_scale_rows: self.block_scale_rows.without_buffers(),
        }
    }
}
