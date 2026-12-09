use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

#[derive(Clone, Copy, Debug)]
pub enum ProjectionInput<'region> {
    Bf16(&'region CudaDeviceRegion),
    Fp8E4m3 {
        bf16_rows: &'region CudaDeviceRegion,
        fp8_e4m3_token_rows: Fp8E4m3ActivationRowsAndRowScales,
    },
    Nvfp4 {
        bf16_rows: &'region CudaDeviceRegion,
        nvfp4_quantized_rows: Nvfp4ActivationRowsAndBlockScales,
    },
}

impl<'region> ProjectionInput<'region> {
    #[must_use]
    pub const fn bf16_rows(self) -> &'region CudaDeviceRegion {
        match self {
            Self::Bf16(bf16_rows)
            | Self::Fp8E4m3 { bf16_rows, .. }
            | Self::Nvfp4 { bf16_rows, .. } => bf16_rows,
        }
    }
}
