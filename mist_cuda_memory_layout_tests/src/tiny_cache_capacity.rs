use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;

#[must_use]
pub const fn tiny_cache_capacity() -> CudaCacheCapacity {
    CudaCacheCapacity {
        kv_page_count: 3,
        state_slot_count: 2,
        tokens_per_kv_page: NonZeroU32::MIN.saturating_add(63),
    }
}
