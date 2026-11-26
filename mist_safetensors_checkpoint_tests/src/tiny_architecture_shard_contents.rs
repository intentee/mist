use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

/// # Errors
///
/// Returns the [`SyntheticSafetensorsShardError`] of contents that cannot be generated.
pub fn tiny_architecture_shard_contents()
-> Result<SafetensorsShardContents, SyntheticSafetensorsShardError> {
    SyntheticSafetensorsShard { seed: 1 }.generate_contents(&tiny_qwen3_5_architecture())
}
