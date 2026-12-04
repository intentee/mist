use std::num::NonZeroU64;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaActivationStoreAndKvPageSize {
    pub activation_store: CudaDeviceRegion,
    pub whole_model_bytes_per_kv_page: NonZeroU64,
}
