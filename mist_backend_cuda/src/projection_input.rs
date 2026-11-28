use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernels::fp8_e4m3_token_rows::Fp8E4m3TokenRows;

#[derive(Clone, Copy, Debug)]
pub enum ProjectionInput<'region> {
    Bf16Rows(&'region CudaDeviceRegion),
    Bf16RowsAndTheirFp8E4m3TokenRows {
        bf16_rows: &'region CudaDeviceRegion,
        fp8_e4m3_token_rows: Fp8E4m3TokenRows,
    },
}

impl<'region> ProjectionInput<'region> {
    #[must_use]
    pub const fn bf16_rows(self) -> &'region CudaDeviceRegion {
        match self {
            Self::Bf16Rows(bf16_rows)
            | Self::Bf16RowsAndTheirFp8E4m3TokenRows { bf16_rows, .. } => bf16_rows,
        }
    }
}
