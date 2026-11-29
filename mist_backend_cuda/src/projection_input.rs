use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernels::fp8_e4m3_token_rows::Fp8E4m3TokenRows;
use mist_cuda_kernels::nvfp4_token_rows::Nvfp4TokenRows;

#[derive(Clone, Copy, Debug)]
pub enum ProjectionInput<'region> {
    Bf16(&'region CudaDeviceRegion),
    Fp8E4m3 {
        bf16_rows: &'region CudaDeviceRegion,
        fp8_e4m3_token_rows: Fp8E4m3TokenRows,
    },
    Nvfp4 {
        bf16_rows: &'region CudaDeviceRegion,
        nvfp4_token_rows: Nvfp4TokenRows,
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
