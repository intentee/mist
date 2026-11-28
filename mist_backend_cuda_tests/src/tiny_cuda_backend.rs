use std::num::NonZeroU32;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

use crate::tiny_cuda_backend_error::TinyCudaBackendError;
use crate::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;

fn every_token_id(embedding_row_count: NonZeroU32) -> AllowedTokenIdSet {
    AllowedTokenIdSet {
        bit_words: (0..embedding_row_count.get().div_ceil(u32::BITS))
            .map(|_| u32::MAX)
            .collect(),
    }
}

fn tiny_cuda_backend_of_vocabulary(
    architecture: &dyn ModelArchitecture,
    kv_page_count: u64,
    state_slot_count: u64,
    logit_readout: CudaLogitReadout,
    hidden_state_readout: &CudaHiddenStateReadout,
    contents: &SafetensorsShardContents,
    vocabulary_of_embedding_rows: impl FnOnce(NonZeroU32) -> AllowedTokenIdSet,
) -> Result<CudaBackend, TinyCudaBackendError> {
    let max_context_tokens: u64 = 128;
    let shard = WrittenShard::write(contents).map_err(TinyCudaBackendError::ShardNotWritten)?;
    let kernels = CudaDevice::open(0)
        .map_err(TinyCudaBackendError::DeviceNotOpened)
        .and_then(|device| {
            CudaKernels::load(device).map_err(TinyCudaBackendError::KernelsNotLoaded)
        })?;

    let weights =
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(architecture, &[shard.path])
            .map_err(TinyCudaBackendError::CheckpointNotValidated)
            .and_then(|checkpoint| {
                CudaModelWeights::of_architecture(architecture, checkpoint)
                    .map_err(TinyCudaBackendError::ModelWeightsNotDescribable)
            })?;
    let reserved_backend = ReservedCudaBackend::reserve(
        kernels,
        &weights.decoder_layout,
        logit_readout,
        hidden_state_readout,
        Rtx5090.memory_budget_bytes(),
        max_context_tokens,
    )
    .map_err(TinyCudaBackendError::BackendNotLoaded)?;
    let BackendProfile {
        tokens_per_kv_page,
        memory_footprint:
            BackendMemoryFootprint {
                bytes_per_kv_page,
                bytes_per_state_slot,
                ..
            },
        ..
    } = reserved_backend.fixed_memory.profile;
    let capacity_plan = CapacityPlan {
        bytes_per_kv_page: bytes_per_kv_page.get(),
        kv_page_count,
        state_slot_count,
        max_kv_pages_per_sequence: max_context_tokens.div_ceil(tokens_per_kv_page.get()),
        kv_pages_per_state_snapshot: bytes_per_state_slot.div_ceil(bytes_per_kv_page.get()),
    };

    let vocabulary_token_ids =
        vocabulary_of_embedding_rows(weights.decoder_layout.embedding.row_count);

    CudaBackend::load(
        reserved_backend,
        &weights,
        &capacity_plan,
        Arc::new(vocabulary_token_ids),
    )
    .map_err(TinyCudaBackendError::BackendNotLoaded)
}

/// # Errors
///
/// Returns the [`TinyCudaBackendError`] of a synthetic shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend(
    architecture: &dyn ModelArchitecture,
    kv_page_count: u64,
    state_slot_count: u64,
    logit_readout: CudaLogitReadout,
    hidden_state_readout: &CudaHiddenStateReadout,
) -> Result<CudaBackend, TinyCudaBackendError> {
    tiny_cuda_backend_of_vocabulary(
        architecture,
        kv_page_count,
        state_slot_count,
        logit_readout,
        hidden_state_readout,
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(architecture)
            .map_err(TinyCudaBackendError::ShardNotGenerated)?,
        every_token_id,
    )
}

/// # Errors
///
/// Returns the [`TinyCudaBackendError`] of a shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend_of_contents(
    architecture: &dyn ModelArchitecture,
    contents: &SafetensorsShardContents,
) -> Result<CudaBackend, TinyCudaBackendError> {
    tiny_cuda_backend_of_vocabulary(
        architecture,
        8,
        3,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        contents,
        every_token_id,
    )
}

/// # Errors
///
/// Returns the [`TinyCudaBackendError`] of a synthetic shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend_with_empty_vocabulary(
    architecture: &dyn ModelArchitecture,
    kv_page_count: u64,
    state_slot_count: u64,
) -> Result<CudaBackend, TinyCudaBackendError> {
    tiny_cuda_backend_of_vocabulary(
        architecture,
        kv_page_count,
        state_slot_count,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(architecture)
            .map_err(TinyCudaBackendError::ShardNotGenerated)?,
        |_| AllowedTokenIdSet {
            bit_words: Vec::new(),
        },
    )
}

/// # Errors
///
/// Returns the [`TinyCudaBackendError`] of a synthetic shard whose embedding row cannot be replaced, or of a device, kernels or backend that cannot be set up.
pub fn tiny_cuda_qwen3_5_backend_with_non_finite_embedding_row(
    token_id: usize,
) -> Result<CudaBackend, TinyCudaBackendError> {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let row_width = usize::try_from(architecture.hidden_size)
        .map_err(TinyCudaBackendError::EmbeddingWidthExceedsUsize)?;

    tiny_cuda_backend_of_vocabulary(
        &architecture,
        8,
        3,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&architecture)
            .and_then(|contents| {
                contents.with_row_replaced(
                    &Qwen3_5TensorName::EmbedTokens
                        .checkpoint_name(&architecture.checkpoint_layout),
                    token_id,
                    &architecture
                        .checkpoint_weight_dtypes
                        .embedding
                        .dtype()
                        .encode_from_f32(&vec![f32::NAN; row_width]),
                )
            })
            .map_err(TinyCudaBackendError::ShardNotGenerated)?,
        every_token_id,
    )
}
