use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;

use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

pub struct InitializedDeviceAllocation<TValue> {
    pub allocation: CudaDeviceAllocation,
    pub value: TValue,
}

impl<TValue> InitializedDeviceAllocation<TValue> {
    pub fn initialize_or_free(
        device: &CudaDevice,
        allocation: CudaDeviceAllocation,
        initialize: impl FnOnce(&CudaDeviceRegion) -> Result<TValue, Qwen4CudaBackendError>,
    ) -> Result<Self, Qwen4CudaBackendError> {
        match initialize(&allocation.region) {
            Ok(value) => Ok(Self { allocation, value }),
            Err(error) => {
                let _: Result<(), _> = device.free_memory(allocation);
                Err(error)
            }
        }
    }
}
