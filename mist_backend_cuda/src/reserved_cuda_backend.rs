use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::num::NonZeroUsize;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;
use mist_cuda_memory_layout::unplaced_arena_array::UnplacedArenaArray;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::embedding_layout::EmbeddingLayout;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::cuda_backend_error::CudaBackendError;
use crate::step_limits::StepLimits;

const TOKENS_PER_KV_PAGE: NonZeroU32 = NonZeroU32::MIN.saturating_add(63);
const STEP_TOKEN_BUDGET: NonZeroU32 = NonZeroU32::MIN.saturating_add(2047);
const MAX_BATCH_ROWS: NonZeroU32 = NonZeroU32::MIN.saturating_add(255);
const GRAPH_POOL_BYTES: u64 = 0;

pub struct ReservedCudaBackend {
    pub kernels: CudaKernels,
    pub arena: CudaDeviceAllocation,
    pub fixed_layout: CudaMemoryLayout<UnplacedArenaArray>,
    pub step_capacity: CudaStepCapacity,
    pub profile: BackendProfile,
}

impl ReservedCudaBackend {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a memory budget the device cannot allocate, of a layout that overflows, or of a decoder whose KV pages hold no bytes.
    pub fn reserve(
        kernels: CudaKernels,
        decoder_layout: &DecoderLayout,
        logit_readout: CudaLogitReadout,
        memory_budget_bytes: u64,
        max_context_tokens: u64,
    ) -> Result<Self, CudaBackendError> {
        let tokens_per_kv_page = NonZeroU64::from(TOKENS_PER_KV_PAGE);
        let max_kv_pages_per_sequence = max_context_tokens.div_ceil(tokens_per_kv_page.get());

        Self::step_capacity(max_kv_pages_per_sequence).and_then(|step_capacity| {
            usize::try_from(memory_budget_bytes)
                .map_err(CudaBackendError::ArenaByteCountExceedsUsize)
                .and_then(|arena_byte_count| {
                    kernels
                        .device()
                        .allocate_memory(arena_byte_count)
                        .map_err(|source| CudaBackendError::ArenaNotAllocated {
                            arena_byte_count,
                            source,
                        })
                })
                .and_then(|arena| {
                    CudaMemoryLayout::of_weights_and_workspace(
                        decoder_layout,
                        step_capacity,
                        TOKENS_PER_KV_PAGE,
                        logit_readout,
                        arena.device_pointer,
                    )
                    .map_err(CudaBackendError::DeviceMemoryNotLaidOut)
                    .and_then(|fixed_layout| {
                        NonZeroU64::new(fixed_layout.bytes_per_kv_page)
                            .ok_or(CudaBackendError::DecoderWithoutFullAttentionLayers)
                            .map(|bytes_per_kv_page| Self {
                                profile: BackendProfile {
                                    tokens_per_kv_page,
                                    max_kv_pages_per_sequence,
                                    step_token_budget: NonZeroU64::from(STEP_TOKEN_BUDGET),
                                    state_slot_count: u64::from(MAX_BATCH_ROWS.get()),
                                    memory_footprint: BackendMemoryFootprint {
                                        weights_and_workspace_bytes: fixed_layout
                                            .weights_and_workspace_bytes,
                                        graph_pool_bytes: GRAPH_POOL_BYTES,
                                        bytes_per_kv_page,
                                        bytes_per_state_slot: fixed_layout.bytes_per_state_slot,
                                    },
                                },
                                kernels,
                                arena,
                                fixed_layout,
                                step_capacity,
                            })
                    })
                })
        })
    }

    pub(crate) fn step_limits(
        &self,
        DecoderLayout {
            embedding: EmbeddingLayout { row_count, .. },
            ..
        }: &DecoderLayout,
        &CapacityPlan {
            kv_page_count,
            state_slot_count,
            ..
        }: &CapacityPlan,
    ) -> Result<StepLimits, CudaBackendError> {
        let CudaStepCapacity {
            token_budget,
            batch_row_capacity,
            page_table_entry_capacity,
        } = self.step_capacity;

        usize::try_from(token_budget.get())
            .map_err(CudaBackendError::StepTokenBudgetExceedsUsize)
            .and_then(|token_budget| {
                NonZeroUsize::try_from(batch_row_capacity)
                    .map_err(CudaBackendError::BatchRowCapacityExceedsUsize)
                    .and_then(|batch_row_capacity| {
                        usize::try_from(page_table_entry_capacity.get())
                            .map_err(CudaBackendError::PageTableEntryCapacityExceedsUsize)
                            .and_then(|page_table_entry_capacity| {
                                NonZeroU64::new(state_slot_count)
                                    .ok_or(CudaBackendError::CapacityPlanWithoutStateSlots)
                                    .and_then(|state_slot_count| {
                                        NonZeroU32::try_from(state_slot_count)
                                            .map_err(CudaBackendError::CapacityPlanStateSlotsExceedU32)
                                    })
                                    .and_then(|state_slot_count| {
                                        NonZeroU64::new(kv_page_count)
                                            .ok_or(CudaBackendError::CapacityPlanWithoutKvPages)
                                            .and_then(|kv_page_count| {
                                                NonZeroU32::try_from(kv_page_count)
                                                    .map_err(CudaBackendError::CapacityPlanKvPagesExceedU32)
                                            })
                                            .and_then(|kv_page_count| {
                                                let kv_slots_exceed_u32 =
                                                    CudaBackendError::CapacityPlanKvSlotsExceedU32 {
                                                        kv_page_count: kv_page_count.get(),
                                                        tokens_per_kv_page: TOKENS_PER_KV_PAGE.get(),
                                                    };

                                                kv_page_count
                                                    .checked_mul(TOKENS_PER_KV_PAGE)
                                                    .ok_or(kv_slots_exceed_u32)
                                                    .map(|key_value_slot_count| StepLimits {
                                                        token_budget,
                                                        batch_row_capacity,
                                                        page_table_entry_capacity,
                                                        state_slot_count,
                                                        kv_page_count: kv_page_count.get(),
                                                        key_value_slot_count,
                                                        tokens_per_kv_page: TOKENS_PER_KV_PAGE,
                                                        embedding_row_count: row_count.get(),
                                                    })
                                            })
                                    })
                            })
                    })
            })
    }

    fn step_capacity(max_kv_pages_per_sequence: u64) -> Result<CudaStepCapacity, CudaBackendError> {
        let batch_row_capacity = MAX_BATCH_ROWS.get();

        u32::try_from(max_kv_pages_per_sequence)
            .map_err(CudaBackendError::MaxKvPagesPerSequenceExceedsU32)
            .and_then(|max_kv_pages_per_sequence| {
                max_kv_pages_per_sequence
                    .checked_mul(batch_row_capacity)
                    .ok_or(CudaBackendError::PageTableCapacityExceedsU32 {
                        max_kv_pages_per_sequence,
                        batch_row_capacity,
                    })
            })
            .and_then(|page_table_entry_count| {
                NonZeroU32::new(page_table_entry_count)
                    .ok_or(CudaBackendError::MaxContextWithoutKvPages)
            })
            .map(|page_table_entry_capacity| CudaStepCapacity {
                token_budget: STEP_TOKEN_BUDGET,
                batch_row_capacity: MAX_BATCH_ROWS,
                page_table_entry_capacity,
            })
    }
}
