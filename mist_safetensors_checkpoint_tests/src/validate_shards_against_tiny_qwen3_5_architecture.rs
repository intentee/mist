use std::path::PathBuf;

use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

/// # Errors
///
/// Returns the [`SafetensorsCheckpointError`] of shards that are not a valid checkpoint of the tiny Qwen3.5 architecture.
pub fn validate_shards_against_tiny_qwen3_5_architecture(
    shard_paths: &[PathBuf],
) -> Result<ValidatedSafetensorsCheckpoint, SafetensorsCheckpointError> {
    ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &tiny_qwen3_5_architecture(),
        shard_paths,
    )
}
