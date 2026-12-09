use std::num::NonZeroU32;

use mist_cuda_arena_layout::cuda_step_capacity::CudaStepCapacity;
use mist_cuda_paged_attention_kernels::attend_heads::AttendHeads;
use mist_cuda_step_metadata_builder::host_step_capacity::HostStepCapacity;

use crate::constants::MAX_BATCH_ROWS;
use crate::constants::STEP_TOKEN_BUDGET;
use crate::constants::TOKENS_PER_KV_PAGE;
use crate::cuda_backend_error::CudaBackendError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaBackendStepCapacity {
    pub device: CudaStepCapacity,
    pub(crate) host: HostStepCapacity,
}

impl CudaBackendStepCapacity {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a context that needs no KV page or more KV page table entries than 32 bits count, or of a step capacity that does not fit usize.
    pub fn of_max_context_tokens(max_context_tokens: u64) -> Result<Self, CudaBackendError> {
        u32::try_from(max_context_tokens.div_ceil(u64::from(TOKENS_PER_KV_PAGE.get())))
            .map_err(CudaBackendError::MaxKvPagesPerSequenceExceedsU32)
            .and_then(|max_kv_pages_per_sequence| {
                NonZeroU32::new(max_kv_pages_per_sequence)
                    .ok_or(CudaBackendError::ZeroMaxContextTokens)
            })
            .and_then(|max_kv_pages_per_sequence| {
                max_kv_pages_per_sequence
                    .checked_mul(MAX_BATCH_ROWS)
                    .ok_or(CudaBackendError::KvPageTableEntryCountExceedsU32 {
                        max_kv_pages_per_sequence,
                        batch_row_capacity: MAX_BATCH_ROWS,
                    })
                    .map(|kv_page_table_entry_count| CudaStepCapacity {
                        token_budget: STEP_TOKEN_BUDGET,
                        batch_row_capacity: MAX_BATCH_ROWS,
                        max_kv_pages_per_sequence,
                        kv_page_table_entry_count,
                        attention_key_split_record_capacity: AttendHeads::key_split_record_capacity(
                            max_kv_pages_per_sequence.saturating_mul(TOKENS_PER_KV_PAGE),
                        ),
                        mid_segment_snapshot_capacity: Self::mid_segment_snapshot_capacity(),
                    })
            })
            .and_then(|device| {
                HostStepCapacity::of_cuda_step_capacity(&device)
                    .map_err(CudaBackendError::HostStepCapacityNotDerived)
                    .map(|host| Self { device, host })
            })
    }
    /// The engine saves snapshots at multiples of the snapshot interval, at least one KV page long; those strictly inside a round's segments number at most one per segment plus one per KV page of the round's token budget.
    const fn mid_segment_snapshot_capacity() -> NonZeroU32 {
        MAX_BATCH_ROWS.saturating_add(STEP_TOKEN_BUDGET.get().div_ceil(TOKENS_PER_KV_PAGE.get()))
    }
}
