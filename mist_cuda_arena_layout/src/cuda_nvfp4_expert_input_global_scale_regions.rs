use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaNvfp4ExpertInputGlobalScaleRegions {
    pub gate_and_up: CudaDeviceRegion,
    pub down_per_expert: CudaDeviceRegion,
}
