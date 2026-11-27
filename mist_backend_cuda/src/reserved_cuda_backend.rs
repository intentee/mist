use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;
use mist_decoder_layout::decoder_layout::DecoderLayout;

use crate::constants::MAX_BATCH_ROWS;
use crate::constants::TOKENS_PER_KV_PAGE;
use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_fixed_memory::CudaFixedMemory;

const STEP_TOKEN_BUDGET: NonZeroU32 = NonZeroU32::MIN.saturating_add(2047);
const GRAPH_POOL_BYTES: u64 = 0;

pub struct ReservedCudaBackend {
    pub kernels: CudaKernels,
    pub arena: CudaDeviceAllocation,
    pub fixed_memory: CudaFixedMemory,
}

impl ReservedCudaBackend {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a memory budget the device cannot allocate, of a layout that overflows, or of a decoder whose KV pages hold no bytes.
    pub fn reserve(
        kernels: CudaKernels,
        decoder_layout: &DecoderLayout,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        memory_budget_bytes: u64,
        max_context_tokens: u64,
    ) -> Result<Self, CudaBackendError> {
        u32::try_from(max_context_tokens.div_ceil(u64::from(TOKENS_PER_KV_PAGE.get())))
            .map_err(CudaBackendError::MaxKvPagesPerSequenceExceedsU32)
            .and_then(|max_kv_pages_per_sequence| {
                NonZeroU32::new(max_kv_pages_per_sequence)
                    .ok_or(CudaBackendError::ZeroMaxContextTokens)
            })
            .and_then(|max_kv_pages_per_sequence| {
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
                        Self::laid_out_fixed_memory(
                            decoder_layout,
                            logit_readout,
                            hidden_state_readout,
                            arena.device_pointer,
                            max_kv_pages_per_sequence,
                            MAX_BATCH_ROWS,
                        )
                        .map(|fixed_memory| Self {
                            kernels,
                            arena,
                            fixed_memory,
                        })
                    })
            })
    }

    pub(crate) fn laid_out_fixed_memory(
        decoder_layout: &DecoderLayout,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        base_device_pointer: u64,
        max_kv_pages_per_sequence: NonZeroU32,
        batch_row_capacity: NonZeroU32,
    ) -> Result<CudaFixedMemory, CudaBackendError> {
        max_kv_pages_per_sequence
            .checked_mul(batch_row_capacity)
            .ok_or(CudaBackendError::KvPageTableEntryCountExceedsU32 {
                max_kv_pages_per_sequence,
                batch_row_capacity,
            })
            .map(|kv_page_table_entry_count| CudaStepCapacity {
                token_budget: STEP_TOKEN_BUDGET,
                batch_row_capacity,
                max_kv_pages_per_sequence,
                kv_page_table_entry_count,
            })
            .and_then(|step_capacity| {
                CudaMemoryLayout::of_weights_and_workspace(
                    decoder_layout,
                    step_capacity,
                    TOKENS_PER_KV_PAGE,
                    logit_readout,
                    hidden_state_readout,
                    base_device_pointer,
                )
                .map_err(CudaBackendError::DeviceMemoryNotLaidOut)
                .and_then(|fixed_layout| {
                    NonZeroU64::new(fixed_layout.bytes_per_kv_page)
                        .ok_or(CudaBackendError::DecoderWithoutFullAttentionLayers)
                        .map(|bytes_per_kv_page| CudaFixedMemory {
                            profile: BackendProfile {
                                tokens_per_kv_page: NonZeroU64::from(TOKENS_PER_KV_PAGE),
                                max_kv_pages_per_sequence: u64::from(
                                    max_kv_pages_per_sequence.get(),
                                ),
                                step_token_budget: NonZeroU64::from(STEP_TOKEN_BUDGET),
                                state_slot_count: u64::from(batch_row_capacity.get()),
                                memory_footprint: BackendMemoryFootprint {
                                    weights_and_workspace_bytes: fixed_layout
                                        .weights_and_workspace_bytes,
                                    graph_pool_bytes: GRAPH_POOL_BYTES,
                                    bytes_per_kv_page,
                                    bytes_per_state_slot: fixed_layout.bytes_per_state_slot,
                                },
                            },
                            fixed_layout,
                            step_capacity,
                        })
                })
            })
    }
}
