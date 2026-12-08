use std::num::NonZeroU64;

use crate::cuda_tensor_map_swizzle::CudaTensorMapSwizzle;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaTensorMapByteRows {
    pub device_pointer: u64,
    pub row_byte_count: NonZeroU64,
    pub row_count: u64,
    pub box_row_bytes: u32,
    pub box_rows: u32,
    pub swizzle: CudaTensorMapSwizzle,
}
