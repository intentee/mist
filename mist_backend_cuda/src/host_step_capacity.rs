use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;

use crate::cuda_backend_error::CudaBackendError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostStepCapacity {
    pub token_budget: usize,
    pub batch_row_capacity: NonZeroUsize,
    pub max_kv_pages_per_sequence: usize,
    pub attention_key_split_record_capacity: NonZeroU32,
}

impl HostStepCapacity {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a token budget, batch rows or KV pages per sequence that does not fit usize.
    pub fn of_cuda_step_capacity(
        &CudaStepCapacity {
            token_budget,
            batch_row_capacity,
            max_kv_pages_per_sequence,
            attention_key_split_record_capacity,
            ..
        }: &CudaStepCapacity,
    ) -> Result<Self, CudaBackendError> {
        usize::try_from(token_budget.get())
            .map_err(CudaBackendError::StepTokenBudgetExceedsUsize)
            .and_then(|token_budget| {
                NonZeroUsize::try_from(batch_row_capacity)
                    .map_err(CudaBackendError::BatchRowCapacityExceedsUsize)
                    .and_then(|batch_row_capacity| {
                        usize::try_from(max_kv_pages_per_sequence.get())
                            .map_err(CudaBackendError::MaxKvPagesPerSequenceExceedsUsize)
                            .map(|max_kv_pages_per_sequence| Self {
                                token_budget,
                                batch_row_capacity,
                                max_kv_pages_per_sequence,
                                attention_key_split_record_capacity,
                            })
                    })
            })
    }
}
