use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKvCacheElementRegions {
    Bf16,
    Fp8E4m3 {
        key_scale: CudaDeviceRegion,
        value_scale: CudaDeviceRegion,
    },
}
