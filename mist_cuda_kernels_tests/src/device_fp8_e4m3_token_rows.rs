use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;

pub struct DeviceFp8E4m3TokenRows {
    pub code_rows: CudaDeviceAllocation,
    pub token_scales: CudaDeviceAllocation,
}
