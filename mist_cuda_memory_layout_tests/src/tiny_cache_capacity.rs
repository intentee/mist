use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;

#[must_use]
pub const fn tiny_cache_capacity() -> CudaCacheCapacity {
    CudaCacheCapacity {
        kv_pages: NonZeroU32::MIN.saturating_add(2),
        state_slots: NonZeroU32::MIN.saturating_add(1),
    }
}
