use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StaticKvCacheScales {
    pub key_scale: CudaDeviceRegion,
    pub value_scale: CudaDeviceRegion,
}
