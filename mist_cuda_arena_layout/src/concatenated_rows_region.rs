use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConcatenatedRowsRegion {
    pub region: CudaDeviceRegion,
    pub row_count: u32,
}
