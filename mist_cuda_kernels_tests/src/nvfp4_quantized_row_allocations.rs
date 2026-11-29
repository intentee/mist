use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::nvfp4_quantized_rows::Nvfp4QuantizedRows;

#[derive(Debug)]
pub struct Nvfp4QuantizedRowAllocations {
    pub packed_code_rows: CudaDeviceAllocation,
    pub block_scale_rows: CudaDeviceAllocation,
}

impl Nvfp4QuantizedRowAllocations {
    #[must_use]
    pub fn regions(&self) -> Nvfp4QuantizedRows {
        Nvfp4QuantizedRows {
            packed_code_rows: *self.packed_code_rows,
            block_scale_rows: *self.block_scale_rows,
        }
    }
}
