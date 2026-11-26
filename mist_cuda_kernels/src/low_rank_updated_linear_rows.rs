use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::linear_rows::LinearRows;

#[derive(Clone, Copy, Debug)]
pub struct LowRankUpdatedLinearRows<'allocations> {
    pub linear_rows: LinearRows<'allocations>,
    pub low_rank_rows: &'allocations CudaDeviceRegion,
    pub up_weight: &'allocations CudaDeviceRegion,
    pub rank: NonZeroU32,
    pub scale: f64,
}
