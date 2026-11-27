use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaReturnedReadoutPlane {
    pub rows: CudaDeviceRegion,
    pub width: usize,
}
