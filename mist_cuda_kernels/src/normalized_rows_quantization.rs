use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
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

impl WithoutBuffers for NormalizedRowsQuantization {
    fn without_buffers(self) -> Self {
        match self {
            Self::Fp8E4m3(fp8_e4m3) => Self::Fp8E4m3(fp8_e4m3.without_buffers()),
            Self::Nvfp4 {
                input_global_scale,
                quantized_rows,
                row_bytes,
            } => Self::Nvfp4 {
                input_global_scale: input_global_scale.without_buffers(),
                quantized_rows: quantized_rows.without_buffers(),
                row_bytes,
            },
        }
    }
}
