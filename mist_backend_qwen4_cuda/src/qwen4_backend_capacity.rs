use std::num::NonZeroU32;

use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;

/// Static device and host pool capacities for [`crate::qwen4_cuda_backend::Qwen4CudaBackend`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen4BackendCapacity {
    pub max_tokens_per_step: NonZeroU32,
    pub max_sequences_per_step: NonZeroU32,
    pub recurrent_state_slot_count: NonZeroU32,
    pub recurrent_state_snapshot_slot_count: u32,
    pub kv_page_count: NonZeroU32,
    pub tokens_per_kv_page: NonZeroU32,
    pub max_kv_pages_per_sequence: NonZeroU32,
    pub logit_readout_row_capacity: NonZeroU32,
}

impl Qwen4BackendCapacity {
    pub(crate) fn key_blocks_per_kv_page(
        &self,
        &Qwen4ModelDimensions {
            indexer_compress_ratio,
            ..
        }: &Qwen4ModelDimensions,
    ) -> u32 {
        self.tokens_per_kv_page
            .get()
            .checked_div(indexer_compress_ratio.get())
            .unwrap_or(0)
    }

    pub(crate) fn total_recurrent_slots(&self) -> Option<NonZeroU32> {
        self.recurrent_state_slot_count
            .get()
            .checked_add(self.recurrent_state_snapshot_slot_count)
            .and_then(NonZeroU32::new)
    }

    pub(crate) fn validate(
        &self,
        &Qwen4ModelDimensions {
            indexer_compress_ratio,
            ..
        }: &Qwen4ModelDimensions,
    ) -> Result<(), Qwen4CudaBackendError> {
        let valid = self
            .tokens_per_kv_page
            .get()
            .is_multiple_of(indexer_compress_ratio.get())
            && self.max_sequences_per_step.get() <= self.recurrent_state_slot_count.get()
            && self.max_kv_pages_per_sequence.get() <= self.kv_page_count.get()
            && self.total_recurrent_slots().is_some();

        valid
            .then_some(())
            .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
                reason: "backend capacity violates page, slot, or compression invariants",
            })
    }
}
