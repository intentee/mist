use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

use crate::written_shard_error::WrittenShardError;

/// # Errors
///
/// Returns [`WrittenShardError::TinyArchitectureNotDerivable`] when the tiny architecture has no tensor schemas, or [`WrittenShardError::ContentsNotGenerated`] when its contents cannot be generated.
pub fn tiny_architecture_shard_contents() -> Result<SafetensorsShardContents, WrittenShardError> {
    tiny_qwen3_5_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .ok_or(WrittenShardError::TinyArchitectureNotDerivable)
        .and_then(|DecoderLayoutAndTensorSchemas { tensor_schemas, .. }| {
            SyntheticSafetensorsShard { seed: 1 }
                .generate_contents(&tensor_schemas)
                .map_err(WrittenShardError::ContentsNotGenerated)
        })
}
