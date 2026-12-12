use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct QsaLayerKvPages {
    pub keys: CudaDeviceRegion,
    pub values: CudaDeviceRegion,
    pub compressed_keys: CudaDeviceRegion,
}
