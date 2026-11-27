use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaReadoutPlaneRows {
    Bf16(CudaDeviceRegion),
    F32(CudaDeviceRegion),
}
