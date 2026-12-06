use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionInputQuantization {
    Bf16,
    Fp8E4m3,
    Nvfp4 {
        input_global_scale: CudaDeviceRegion,
        input_row_bytes: Nvfp4RowBytes,
    },
}
