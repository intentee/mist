use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Nvfp4ExpertInputRows {
    GroupedRows(Nvfp4ActivationRowsAndBlockScales),
    TokenRows {
        token_rows: Nvfp4ActivationRowsAndBlockScales,
        token_count: NonZeroU32,
        grouped_row_token_indices: CudaDeviceRegion,
    },
}
