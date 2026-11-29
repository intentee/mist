use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionInputQuantization {
    Bf16,
    Fp8E4m3,
    Nvfp4 {
        input_global_scale: CudaDeviceRegion,
    },
}
