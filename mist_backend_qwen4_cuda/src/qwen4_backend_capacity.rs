use std::num::NonZeroU32;

use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;

use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;

const SERVING_TOKENS_PER_KV_PAGE: u32 = 64;
const SERVING_MAX_TOKENS_PER_STEP: u32 = 512;
const SERVING_LOGIT_READOUT_ROW_CAPACITY: u32 = 64;
const SERVING_KV_PAGE_COUNT: u32 = 2_048;
const SERVING_SNAPSHOT_SLOT_COUNT: u32 = 10;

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
    pub(crate) const fn for_qwen4_35b_a3b_active_slots(active_slots: NonZeroU32) -> Self {
        let readout_rows = if active_slots.get() > SERVING_LOGIT_READOUT_ROW_CAPACITY {
            active_slots.get()
        } else {
            SERVING_LOGIT_READOUT_ROW_CAPACITY
        };
        Self {
            max_tokens_per_step: NonZeroU32::MIN
                .saturating_add(SERVING_MAX_TOKENS_PER_STEP.saturating_sub(1)),
            max_sequences_per_step: active_slots,
            recurrent_state_slot_count: active_slots,
            recurrent_state_snapshot_slot_count: SERVING_SNAPSHOT_SLOT_COUNT,
            kv_page_count: NonZeroU32::MIN.saturating_add(SERVING_KV_PAGE_COUNT.saturating_sub(1)),
            tokens_per_kv_page: NonZeroU32::MIN
                .saturating_add(SERVING_TOKENS_PER_KV_PAGE.saturating_sub(1)),
            max_kv_pages_per_sequence: NonZeroU32::MIN
                .saturating_add(SERVING_KV_PAGE_COUNT.saturating_sub(1)),
            logit_readout_row_capacity: NonZeroU32::MIN
                .saturating_add(readout_rows.saturating_sub(1)),
        }
    }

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
            && self
                .tokens_per_kv_page
                .get()
                .is_multiple_of(DeltaRuleChunkCoefficients::tokens_per_chunk().get())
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
