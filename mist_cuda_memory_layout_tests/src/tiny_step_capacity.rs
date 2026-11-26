use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;

#[must_use]
pub const fn tiny_step_capacity() -> CudaStepCapacity {
    CudaStepCapacity {
        token_budget: NonZeroU32::MIN.saturating_add(63),
        batch_row_capacity: NonZeroU32::MIN.saturating_add(3),
        page_table_entry_capacity: NonZeroU32::MIN.saturating_add(15),
    }
}
