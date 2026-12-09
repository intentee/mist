use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LaidOutRegion {
    pub region: CudaDeviceRegion,
    pub end_device_pointer: u64,
}
