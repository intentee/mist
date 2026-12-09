use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

#[derive(Debug)]
pub struct Nvfp4QuantizedRowAllocations {
    pub packed_code_rows: CudaDeviceAllocation,
    pub block_scale_rows: CudaDeviceAllocation,
}

impl Nvfp4QuantizedRowAllocations {
    #[must_use]
    pub fn regions(&self) -> Nvfp4ActivationRowsAndBlockScales {
        Nvfp4ActivationRowsAndBlockScales {
            packed_code_rows: *self.packed_code_rows,
            block_scale_rows: *self.block_scale_rows,
        }
    }
}
