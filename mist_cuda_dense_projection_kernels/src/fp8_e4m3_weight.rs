use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fp8E4m3Weight {
    pub code_rows: CudaDeviceRegion,
    pub output_channel_scales: CudaDeviceRegion,
}
