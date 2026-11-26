use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct GatherEmbeddingRows<'allocations> {
    pub embedding_rows: &'allocations CudaDeviceRegion,
    pub embedding_row_count: u32,
    pub column_count: NonZeroU32,
    pub token_ids: &'allocations CudaDeviceRegion,
    pub token_count: NonZeroU32,
    pub gathered_rows: &'allocations CudaDeviceRegion,
}
