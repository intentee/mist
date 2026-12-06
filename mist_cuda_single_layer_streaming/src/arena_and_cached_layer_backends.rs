use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;

use crate::cached_layer_backend::CachedLayerBackend;

pub struct ArenaAndCachedLayerBackends {
    pub arena: CudaDeviceAllocation,
    pub cached_layer_backends: Vec<CachedLayerBackend>,
}
