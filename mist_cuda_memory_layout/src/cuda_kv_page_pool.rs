use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaKvPagePool {
    pub region: CudaDeviceRegion,
    pub bytes_per_kv_page: NonZeroU64,
    pub kv_page_count: NonZeroU32,
    pub elements_per_kv_page: NonZeroU32,
}

impl CudaKvPagePool {
    #[must_use]
    pub fn checked_kv_page(&self, kv_page: u32) -> Option<CudaDeviceRegion> {
        usize::try_from(self.bytes_per_kv_page.get())
            .ok()
            .and_then(|bytes_per_kv_page| {
                (kv_page < self.kv_page_count.get())
                    .then(|| usize::try_from(kv_page).ok())
                    .flatten()
                    .and_then(|kv_page| kv_page.checked_mul(bytes_per_kv_page))
                    .and_then(|byte_offset| {
                        self.region.sub_region(byte_offset, bytes_per_kv_page).ok()
                    })
            })
    }
}
