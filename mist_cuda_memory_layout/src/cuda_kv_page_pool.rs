use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_memory_layout_error::CudaMemoryLayoutError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaKvPagePool {
    pub region: CudaDeviceRegion,
    pub bytes_per_kv_page: NonZeroU64,
    pub kv_page_count: NonZeroU32,
    pub elements_per_kv_page: NonZeroU32,
    pub tokens_per_kv_page: NonZeroU32,
}

impl CudaKvPagePool {
    /// # Errors
    ///
    /// Returns [`CudaMemoryLayoutError::KvPageOutsidePool`] for a page past the pool, or the [`CudaMemoryLayoutError`] of a page whose bytes, index or offset do not fit usize or whose region does not lie inside the pool's.
    pub fn kv_page_region(&self, kv_page: u32) -> Result<CudaDeviceRegion, CudaMemoryLayoutError> {
        usize::try_from(self.bytes_per_kv_page.get())
            .map_err(CudaMemoryLayoutError::BytesPerKvPageExceedsUsize)
            .and_then(|bytes_per_kv_page| {
                (kv_page < self.kv_page_count.get())
                    .then_some(kv_page)
                    .ok_or(CudaMemoryLayoutError::KvPageOutsidePool {
                        kv_page,
                        kv_page_count: self.kv_page_count,
                    })
                    .and_then(|kv_page| {
                        usize::try_from(kv_page).map_err(CudaMemoryLayoutError::KvPageExceedsUsize)
                    })
                    .and_then(|kv_page_index| {
                        kv_page_index
                            .checked_mul(bytes_per_kv_page)
                            .ok_or(CudaMemoryLayoutError::KvPageByteOffsetOverflow { kv_page })
                    })
                    .and_then(|byte_offset| {
                        self.region
                            .sub_region(byte_offset, bytes_per_kv_page)
                            .map_err(CudaMemoryLayoutError::KvPageOutsidePoolRegion)
                    })
            })
    }
}
