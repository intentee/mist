use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormalizedRowsQuantization {
    Fp8E4m3(Fp8E4m3ActivationRowsAndRowScales),
    Nvfp4 {
        input_global_scale: CudaDeviceRegion,
        quantized_rows: Nvfp4ActivationRowsAndBlockScales,
        row_bytes: Nvfp4RowBytes,
    },
}
