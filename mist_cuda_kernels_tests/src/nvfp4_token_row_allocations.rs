use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::nvfp4_token_rows::Nvfp4TokenRows;

#[derive(Debug)]
pub struct Nvfp4TokenRowAllocations {
    pub packed_code_rows: CudaDeviceAllocation,
    pub block_scale_rows: CudaDeviceAllocation,
}

impl Nvfp4TokenRowAllocations {
    #[must_use]
    pub fn regions(&self) -> Nvfp4TokenRows {
        Nvfp4TokenRows {
            packed_code_rows: *self.packed_code_rows,
            block_scale_rows: *self.block_scale_rows,
        }
    }
}
