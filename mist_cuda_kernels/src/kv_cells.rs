use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct KvCells {
    pub key_cells: CudaDeviceRegion,
    pub value_cells: CudaDeviceRegion,
    pub cell_count: NonZeroU32,
    pub tokens_per_page: NonZeroU32,
    pub key_value_head_count: NonZeroU32,
    pub head_dimension: NonZeroU32,
}
