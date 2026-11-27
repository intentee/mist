use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;

use crate::cuda_backend_error::CudaBackendError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaKvPageFragments {
    pages: Vec<Vec<CudaDeviceRegion>>,
    kv_page_count: u32,
    bytes_per_kv_page: usize,
}

impl CudaKvPageFragments {
    pub fn of_memory_layout(
        memory: &CudaMemoryLayout,
        CudaCacheCapacity { kv_pages, .. }: CudaCacheCapacity,
    ) -> Result<Self, CudaBackendError> {
        let kv_page_count = kv_pages.get();

        usize::try_from(memory.bytes_per_kv_page)
            .map_err(CudaBackendError::BytesPerKvPageExceedsUsize)
            .and_then(|bytes_per_kv_page| {
                (0..kv_page_count)
                    .map(|kv_page| {
                        memory.checked_kv_page_fragments(kv_page).ok_or(
                            CudaBackendError::StatePageOutsideCache {
                                state_page: kv_page,
                                kv_page_count,
                            },
                        )
                    })
                    .collect::<Result<Vec<Vec<CudaDeviceRegion>>, CudaBackendError>>()
                    .map(|pages| Self {
                        pages,
                        kv_page_count,
                        bytes_per_kv_page,
                    })
            })
    }

    pub fn snapshot_fragments(
        &self,
        state_pages: &[u32],
        bytes_per_state_slot: usize,
    ) -> Result<Vec<CudaDeviceRegion>, CudaBackendError> {
        state_pages
            .iter()
            .map(|&state_page| {
                usize::try_from(state_page)
                    .map_err(CudaBackendError::StatePageExceedsUsize)
                    .and_then(|page_index| {
                        self.pages.get(page_index).map(Vec::as_slice).ok_or(
                            CudaBackendError::StatePageOutsideCache {
                                state_page,
                                kv_page_count: self.kv_page_count,
                            },
                        )
                    })
            })
            .collect::<Result<Vec<&[CudaDeviceRegion]>, CudaBackendError>>()
            .and_then(|page_fragments| {
                let snapshot_byte_count = state_pages.len().saturating_mul(self.bytes_per_kv_page);

                (snapshot_byte_count >= bytes_per_state_slot)
                    .then(|| page_fragments.concat())
                    .ok_or(CudaBackendError::SnapshotStatePagesHoldLessThanStateSlot {
                        state_page_count: state_pages.len(),
                        snapshot_byte_count,
                        bytes_per_state_slot,
                    })
            })
    }
}
