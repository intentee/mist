use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;

#[must_use]
pub const fn tiny_step_capacity() -> CudaStepCapacity {
    CudaStepCapacity {
        token_budget: NonZeroU32::MIN.saturating_add(63),
        batch_row_capacity: NonZeroU32::MIN.saturating_add(3),
        max_kv_pages_per_sequence: NonZeroU32::MIN.saturating_add(3),
        kv_page_table_entry_count: NonZeroU32::MIN.saturating_add(15),
        mid_segment_snapshot_capacity: NonZeroU32::MIN,
        attention_key_split_record_capacity: NonZeroU32::MIN,
    }
}
