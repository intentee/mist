use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernels::fp8_e4m3_token_rows::Fp8E4m3TokenRows;

#[derive(Clone, Copy, Debug)]
pub enum ProjectionInput<'region> {
    Bf16Rows(&'region CudaDeviceRegion),
    QuantizedToFp8E4m3 {
        rows: &'region CudaDeviceRegion,
        quantized_rows: Fp8E4m3TokenRows,
    },
}

impl<'region> ProjectionInput<'region> {
    #[must_use]
    pub const fn rows(self) -> &'region CudaDeviceRegion {
        match self {
            Self::Bf16Rows(rows) | Self::QuantizedToFp8E4m3 { rows, .. } => rows,
        }
    }
}
