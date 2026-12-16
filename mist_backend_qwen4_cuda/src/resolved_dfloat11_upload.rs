use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;

pub struct ResolvedDfloat11Upload<TValue> {
    pub allocation: Option<CudaDeviceAllocation>,
    pub value: TValue,
}
