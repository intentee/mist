use std::path::PathBuf;

use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

use crate::written_shard_error::WrittenShardError;

/// # Errors
///
/// Returns [`WrittenShardError::TinyArchitectureNotDerivable`] when the tiny architecture has no tensor schemas. Otherwise returns, inside it, the [`SafetensorsCheckpointError`] of shards that are not a valid checkpoint of the tiny Qwen3.5 architecture.
pub fn validate_shards_against_tiny_qwen3_5_architecture(
    shard_paths: &[PathBuf],
) -> Result<Result<ValidatedSafetensorsCheckpoint, SafetensorsCheckpointError>, WrittenShardError> {
    tiny_qwen3_5_architecture()
        .decoder_layout_and_tensor_schemas()
        .map_err(WrittenShardError::TinyArchitectureNotDerivable)
        .map(|DecoderLayoutAndTensorSchemas { tensor_schemas, .. }| {
            ValidatedSafetensorsCheckpoint::read_headers_and_validate(&tensor_schemas, shard_paths)
        })
}
