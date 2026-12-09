use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::fp8_e4m3_token_rows::Fp8E4m3TokenRows;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormalizedRowsQuantization {
    Fp8E4m3(Fp8E4m3TokenRows),
    Nvfp4 {
        input_global_scale: CudaDeviceRegion,
        quantized_rows: Nvfp4QuantizedRows,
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
