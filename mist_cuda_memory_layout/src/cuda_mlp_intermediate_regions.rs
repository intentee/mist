use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaMlpIntermediateRegions {
    pub gate: CudaDeviceRegion,
    pub up: CudaDeviceRegion,
    pub swiglu: CudaDeviceRegion,
}
