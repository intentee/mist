use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleTokenInputs {
    pub queries: CudaDeviceRegion,
    pub keys: CudaDeviceRegion,
    pub values: TokenRowColumns,
    pub token_gates: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub token_count: NonZeroU32,
}
