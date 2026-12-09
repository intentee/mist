use std::num::NonZeroU64;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_step_capacity::CudaStepCapacity;
use mist_cuda_arena_layout::cuda_token_granularity::CudaTokenGranularity;
use mist_cuda_arena_layout::unplaced_kv_page_pool::UnplacedKvPagePool;
use mist_cuda_arena_layout::unplaced_layer_key_or_value_slice_of_every_kv_page::UnplacedLayerKeyOrValueSliceOfEveryKvPage;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;

use crate::constants::MAX_BATCH_ROWS;
use crate::constants::STEP_TOKEN_BUDGET;
use crate::constants::TOKENS_PER_KV_PAGE;
use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_backend_step_capacity::CudaBackendStepCapacity;
use crate::cuda_fixed_memory::CudaFixedMemory;
use crate::kernel_families_and_arena::KernelFamiliesAndArena;

/// The device memory reserved for CUDA graphs: none, because the backend captures no CUDA graphs, which measured slower on the RTX 5090 (TODO.md, "E, CUDA graphs: closed by measurement").
const GRAPH_POOL_BYTES: u64 = 0;

pub struct ReservedCudaBackend {
    pub kernels: KernelFamilies,
    pub arena: CudaDeviceAllocation,
    pub fixed_memory: CudaFixedMemory,
}

impl ReservedCudaBackend {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a layout that overflows or of a decoder whose KV pages hold no bytes.
    pub fn in_arena(
        KernelFamiliesAndArena { kernels, arena }: KernelFamiliesAndArena,
        decoder_layout: &DecoderLayout,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        step_capacity: &CudaBackendStepCapacity,
        forward_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<Self, CudaBackendError> {
        Self::laid_out_fixed_memory(
            decoder_layout,
            logit_readout,
            hidden_state_readout,
            arena.device_pointer,
            step_capacity,
            forward_pass_purpose,
        )
        .map(|fixed_memory| Self {
            kernels,
            arena,
            fixed_memory,
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a memory budget the device cannot allocate, of a layout that overflows, or of a decoder whose KV pages hold no bytes.
    pub fn reserve(
        kernels: KernelFamilies,
        decoder_layout: &DecoderLayout,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        memory_budget_bytes: u64,
        step_capacity: &CudaBackendStepCapacity,
        forward_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<Self, CudaBackendError> {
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
                Self::in_arena(
                    KernelFamiliesAndArena { kernels, arena },
                    decoder_layout,
                    logit_readout,
                    hidden_state_readout,
                    step_capacity,
                    forward_pass_purpose,
                )
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a decoder whose layout overflows or whose KV pages hold no bytes.
    pub fn whole_model_bytes_per_kv_page(
        decoder_layout: &DecoderLayout,
        step_capacity: CudaStepCapacity,
    ) -> Result<NonZeroU64, CudaBackendError> {
        Self::fixed_layout(
            decoder_layout,
            CudaLogitReadout::Disabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            0,
            step_capacity,
            CudaForwardPassPurpose::Serving,
        )
        .map(|CudaMemoryLayout { kv_page_pool, .. }| kv_page_pool.bytes_per_kv_page)
    }

    fn fixed_layout(
        decoder_layout: &DecoderLayout,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        base_device_pointer: u64,
        step_capacity: CudaStepCapacity,
        forward_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<
        CudaMemoryLayout<UnplacedLayerKeyOrValueSliceOfEveryKvPage, UnplacedKvPagePool>,
        CudaBackendError,
    > {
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
    }

    fn laid_out_fixed_memory(
        decoder_layout: &DecoderLayout,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        base_device_pointer: u64,
        step_capacity: &CudaBackendStepCapacity,
        forward_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<CudaFixedMemory, CudaBackendError> {
        Self::fixed_layout(
            decoder_layout,
            logit_readout,
            hidden_state_readout,
            base_device_pointer,
            step_capacity.device,
            forward_pass_purpose,
        )
        .and_then(|fixed_layout| {
            u64::try_from(
                fixed_layout
                    .recurrent_state_fragment_map
                    .kv_pages_per_recurrent_state,
            )
            .map_err(CudaBackendError::KvPagesPerRecurrentStateExceedsU64)
            .map(|kv_pages_per_recurrent_state| CudaFixedMemory {
                profile: BackendProfile {
                    tokens_per_kv_page: NonZeroU64::from(TOKENS_PER_KV_PAGE),
                    max_kv_pages_per_sequence: u64::from(
                        step_capacity.device.max_kv_pages_per_sequence.get(),
                    ),
                    step_token_budget: NonZeroU64::from(STEP_TOKEN_BUDGET),
                    batch_row_capacity: u64::from(MAX_BATCH_ROWS.get()),
                    kv_pages_per_recurrent_state,
                    memory_footprint: BackendMemoryFootprint {
                        weights_and_workspace_bytes: fixed_layout.weights_and_workspace_bytes,
                        graph_pool_bytes: GRAPH_POOL_BYTES,
                        bytes_per_kv_page: fixed_layout.kv_page_pool.bytes_per_kv_page,
                    },
                },
                fixed_layout,
                step_capacity: *step_capacity,
                forward_pass_purpose,
            })
        })
    }
}
