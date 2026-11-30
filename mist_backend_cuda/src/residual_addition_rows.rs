use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct ResidualAdditionRows {
    pub residual: CudaDeviceRegion,
    pub branch: CudaDeviceRegion,
    pub sum: CudaDeviceRegion,
}
