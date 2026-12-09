use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StaticKvCacheScales {
    pub key_scale: CudaDeviceRegion,
    pub value_scale: CudaDeviceRegion,
}

impl WithoutBuffers for StaticKvCacheScales {
    fn without_buffers(self) -> Self {
        Self {
            key_scale: self.key_scale.without_buffers(),
            value_scale: self.value_scale.without_buffers(),
        }
    }
}
