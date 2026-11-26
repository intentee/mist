use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct TokenKeyRanges<'allocations> {
    pub page_table: &'allocations CudaDeviceRegion,
    pub page_table_entry_count: NonZeroU32,
    pub token_page_table_offsets: &'allocations CudaDeviceRegion,
    pub token_positions: &'allocations CudaDeviceRegion,
}
