use mist_decoder_layout_fixtures::tiny_hybrid_decoder::tiny_hybrid_decoder;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

use crate::written_shard_error::WrittenShardError;

/// # Errors
///
/// Returns [`WrittenShardError::TinyArchitectureNotDerivable`] when the tiny architecture has no tensor schemas, or [`WrittenShardError::ContentsNotGenerated`] when its contents cannot be generated.
pub fn tiny_architecture_shard_contents() -> Result<SafetensorsShardContents, WrittenShardError> {
    tiny_hybrid_decoder()
        .decoder_layout_and_tensor_schemas()
        .map_err(WrittenShardError::TinyArchitectureNotDerivable)
        .and_then(|DecoderLayoutAndTensorSchemas { tensor_schemas, .. }| {
            SyntheticSafetensorsShard { seed: 1 }
                .generate_contents(&tensor_schemas)
                .map_err(WrittenShardError::ContentsNotGenerated)
        })
}
