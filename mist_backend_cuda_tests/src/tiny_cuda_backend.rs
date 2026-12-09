use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;

use crate::constants::TINY_MAX_CONTEXT_TOKENS;
use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_capacity_plan::tiny_capacity_plan;
use crate::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use crate::tiny_decoder_layout_and_tensor_schemas::tiny_decoder_layout_and_tensor_schemas;
use crate::tiny_synthetic_shard::TinySyntheticShard;

fn tiny_cuda_backend_of_vocabulary(
    decoder_layout_and_tensor_schemas: &DecoderLayoutAndTensorSchemas,
    logit_readout: CudaLogitReadout,
    hidden_state_readout: &CudaHiddenStateReadout,
    contents: &SafetensorsShardContents,
    vocabulary_of_embedding_rows: impl FnOnce(NonZeroU32) -> AllowedTokenIdSet,
) -> Result<CudaBackend, CudaBackendTestsError> {
    WrittenShard::write(contents)
        .map_err(CudaBackendTestsError::ShardNotWritten)
        .and_then(|WrittenShard { path, .. }| {
            tiny_cuda_backend_of_shard_and_vocabulary(
                decoder_layout_and_tensor_schemas,
                logit_readout,
                hidden_state_readout,
                &path,
                vocabulary_of_embedding_rows,
            )
        })
}

fn tiny_cuda_backend_of_shard_and_vocabulary(
    DecoderLayoutAndTensorSchemas {
        decoder_layout,
        tensor_schemas,
    }: &DecoderLayoutAndTensorSchemas,
    logit_readout: CudaLogitReadout,
    hidden_state_readout: &CudaHiddenStateReadout,
    shard_path: &Path,
    vocabulary_of_embedding_rows: impl FnOnce(NonZeroU32) -> AllowedTokenIdSet,
) -> Result<CudaBackend, CudaBackendTestsError> {
    let kernels = CudaDevice::open(0)
        .map_err(CudaBackendTestsError::DeviceNotOpened)
        .and_then(|device| {
            KernelFamilies::load(device).map_err(CudaBackendTestsError::KernelsNotLoaded)
        })?;
    let checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        tensor_schemas,
        &[shard_path.to_path_buf()],
    )
    .map_err(CudaBackendTestsError::CheckpointNotValidated)?;
    let reserved_backend = CudaBackendStepCapacity::of_max_context_tokens(TINY_MAX_CONTEXT_TOKENS)
        .map_err(CudaBackendTestsError::StepCapacityNotDerived)
        .and_then(|step_capacity| {
            ReservedCudaBackend::reserve(
                kernels,
                decoder_layout,
                logit_readout,
                hidden_state_readout,
                Rtx5090.memory_budget_bytes(),
                &step_capacity,
                CudaForwardPassPurpose::Serving,
            )
            .map_err(CudaBackendTestsError::BackendMemoryNotReserved)
        })?;
    let vocabulary_token_ids = vocabulary_of_embedding_rows(decoder_layout.embedding.row_count);

    CudaBackend::cache_capacity_of_plan(&tiny_capacity_plan(&reserved_backend.fixed_memory.profile))
        .map_err(CudaBackendTestsError::CacheCapacityNotDerived)
        .and_then(|cache_capacity| {
            CudaBackend::load(
                reserved_backend,
                &checkpoint,
                cache_capacity,
                Arc::new(vocabulary_token_ids),
                &mut WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(
                    BTreeSet::new(),
                ),
            )
            .map_err(CudaBackendTestsError::BackendNotLoaded)
        })
}

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a synthetic shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend(
    architecture: &dyn ModelArchitecture,
    logit_readout: CudaLogitReadout,
    hidden_state_readout: &CudaHiddenStateReadout,
) -> Result<CudaBackend, CudaBackendTestsError> {
    tiny_decoder_layout_and_tensor_schemas(architecture).and_then(
        |decoder_layout_and_tensor_schemas| {
            tiny_cuda_backend_of_decoder(
                &decoder_layout_and_tensor_schemas,
                logit_readout,
                hidden_state_readout,
            )
        },
    )
}

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend_of_contents(
    architecture: &dyn ModelArchitecture,
    contents: &SafetensorsShardContents,
) -> Result<CudaBackend, CudaBackendTestsError> {
    tiny_decoder_layout_and_tensor_schemas(architecture).and_then(
        |decoder_layout_and_tensor_schemas| {
            tiny_cuda_backend_of_decoder_and_contents(&decoder_layout_and_tensor_schemas, contents)
        },
    )
}

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a synthetic shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend_of_decoder(
    decoder_layout_and_tensor_schemas: &DecoderLayoutAndTensorSchemas,
    logit_readout: CudaLogitReadout,
    hidden_state_readout: &CudaHiddenStateReadout,
) -> Result<CudaBackend, CudaBackendTestsError> {
    tiny_cuda_backend_of_vocabulary(
        decoder_layout_and_tensor_schemas,
        logit_readout,
        hidden_state_readout,
        &TinySyntheticShard::calibrated_to_unit_activation_absmax()
            .contents_of(decoder_layout_and_tensor_schemas)?,
        AllowedTokenIdSet::every_token_id_below,
    )
}

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend_of_decoder_and_contents(
    decoder_layout_and_tensor_schemas: &DecoderLayoutAndTensorSchemas,
    contents: &SafetensorsShardContents,
) -> Result<CudaBackend, CudaBackendTestsError> {
    tiny_cuda_backend_of_vocabulary(
        decoder_layout_and_tensor_schemas,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        contents,
        AllowedTokenIdSet::every_token_id_below,
    )
}

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend_of_shard(
    architecture: &dyn ModelArchitecture,
    shard_path: &Path,
) -> Result<CudaBackend, CudaBackendTestsError> {
    tiny_decoder_layout_and_tensor_schemas(architecture).and_then(
        |decoder_layout_and_tensor_schemas| {
            tiny_cuda_backend_of_shard_and_vocabulary(
                &decoder_layout_and_tensor_schemas,
                CudaLogitReadout::Enabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                shard_path,
                AllowedTokenIdSet::every_token_id_below,
            )
        },
    )
}

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a synthetic shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend_with_empty_vocabulary(
    architecture: &dyn ModelArchitecture,
) -> Result<CudaBackend, CudaBackendTestsError> {
    tiny_decoder_layout_and_tensor_schemas(architecture).and_then(
        |decoder_layout_and_tensor_schemas| {
            tiny_cuda_backend_of_vocabulary(
                &decoder_layout_and_tensor_schemas,
                CudaLogitReadout::Enabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                &TinySyntheticShard::calibrated_to_unit_activation_absmax()
                    .contents_of(&decoder_layout_and_tensor_schemas)?,
                |_| AllowedTokenIdSet {
                    bit_words: Vec::new(),
                },
            )
        },
    )
}

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a synthetic shard whose embedding row cannot be replaced, or of a device, kernels or backend that cannot be set up.
pub fn tiny_cuda_qwen3_5_backend_with_non_finite_embedding_row(
    token_id: usize,
) -> Result<CudaBackend, CudaBackendTestsError> {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let row_width = usize::try_from(architecture.hidden_size)
        .map_err(CudaBackendTestsError::EmbeddingWidthExceedsUsize)?;
    let decoder_layout_and_tensor_schemas = tiny_decoder_layout_and_tensor_schemas(&architecture)?;
    let embedding = &decoder_layout_and_tensor_schemas.decoder_layout.embedding;

    tiny_cuda_backend_of_vocabulary(
        &decoder_layout_and_tensor_schemas,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&decoder_layout_and_tensor_schemas.tensor_schemas)
            .and_then(|contents| {
                contents.with_row_replaced(
                    &embedding.tensor_name,
                    token_id,
                    &embedding
                        .dtype
                        .dtype()
                        .encode_from_f32(&vec![f32::NAN; row_width]),
                )
            })
            .map_err(CudaBackendTestsError::ShardNotGenerated)?,
        AllowedTokenIdSet::every_token_id_below,
    )
}
