use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::attend_heads::AttendHeads;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;
use mist_cuda_memory_layout::cuda_token_granularity::CudaTokenGranularity;
use mist_decoder_layout::decoder_layout::DecoderLayout;

use crate::constants::MAX_BATCH_ROWS;
use crate::constants::TOKENS_PER_KV_PAGE;
use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_fixed_memory::CudaFixedMemory;
use crate::cuda_forward_pass_purpose::CudaForwardPassPurpose;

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
        forward_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<Self, CudaBackendError> {
        Self::max_kv_pages_per_sequence(max_context_tokens).and_then(|max_kv_pages_per_sequence| {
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
                        forward_pass_purpose,
                    )
                    .map(|fixed_memory| Self {
                        kernels,
                        arena,
                        fixed_memory,
                    })
                })
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a decoder whose layout overflows or whose KV pages hold no bytes.
    pub fn whole_model_bytes_per_kv_page(
        decoder_layout: &DecoderLayout,
        max_context_tokens: u64,
    ) -> Result<NonZeroU64, CudaBackendError> {
        Self::max_kv_pages_per_sequence(max_context_tokens).and_then(|max_kv_pages_per_sequence| {
            Self::laid_out_fixed_memory(
                decoder_layout,
                CudaLogitReadout::Disabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                0,
                max_kv_pages_per_sequence,
                CudaForwardPassPurpose::Serving,
            )
            .map(|CudaFixedMemory { profile, .. }| profile.memory_footprint.bytes_per_kv_page)
        })
    }

    fn laid_out_fixed_memory(
        decoder_layout: &DecoderLayout,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        base_device_pointer: u64,
        max_kv_pages_per_sequence: NonZeroU32,
        forward_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<CudaFixedMemory, CudaBackendError> {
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
            })
            .and_then(|step_capacity| {
                CudaMemoryLayout::of_weights_and_workspace(
                    decoder_layout,
                    step_capacity,
                    CudaTokenGranularity {
                        tokens_per_kv_page: TOKENS_PER_KV_PAGE,
                        tokens_per_delta_rule_chunk: DeltaRuleChunkCoefficients::tokens_per_chunk(),
                    },
                    logit_readout,
                    hidden_state_readout,
                    forward_pass_purpose.layout_scope(),
                    base_device_pointer,
                )
                .map_err(CudaBackendError::DeviceMemoryNotLaidOut)
                .map(|fixed_layout| CudaFixedMemory {
                    profile: BackendProfile {
                        tokens_per_kv_page: NonZeroU64::from(TOKENS_PER_KV_PAGE),
                        max_kv_pages_per_sequence: u64::from(max_kv_pages_per_sequence.get()),
                        step_token_budget: NonZeroU64::from(STEP_TOKEN_BUDGET),
                        batch_row_capacity: u64::from(MAX_BATCH_ROWS.get()),
                        kv_pages_per_recurrent_state: u64::from(
                            fixed_layout
                                .recurrent_state_fragment_map
                                .kv_pages_per_recurrent_state,
                        ),
                        memory_footprint: BackendMemoryFootprint {
                            weights_and_workspace_bytes: fixed_layout.weights_and_workspace_bytes,
                            graph_pool_bytes: GRAPH_POOL_BYTES,
                            bytes_per_kv_page: fixed_layout.kv_page_pool.bytes_per_kv_page,
                        },
                    },
                    fixed_layout,
                    step_capacity,
                    forward_pass_purpose,
                })
            })
    }

    fn max_kv_pages_per_sequence(max_context_tokens: u64) -> Result<NonZeroU32, CudaBackendError> {
        u32::try_from(max_context_tokens.div_ceil(u64::from(TOKENS_PER_KV_PAGE.get())))
            .map_err(CudaBackendError::MaxKvPagesPerSequenceExceedsU32)
            .and_then(|max_kv_pages_per_sequence| {
                NonZeroU32::new(max_kv_pages_per_sequence)
                    .ok_or(CudaBackendError::ZeroMaxContextTokens)
            })
    }
}
