use mist_cuda_model_server::engine_checkpoint_files::EngineCheckpointFiles;
use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_file_path::cached_qwen3_5_0_8b_file_path;
use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_paths_for_role::cached_qwen3_5_0_8b_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

use crate::cached_qwen3_5_0_8b_engine_files_error::CachedQwen3_5_0_8bEngineFilesError;

/// # Errors
///
/// Returns the [`CachedQwen3_5_0_8bEngineFilesError`] of weight shards or a tokenizer that are not in the shared Hugging Face cache.
pub fn cached_qwen3_5_0_8b_engine_files()
-> Result<EngineCheckpointFiles, CachedQwen3_5_0_8bEngineFilesError> {
    Ok(EngineCheckpointFiles {
        weight_shard_paths: cached_qwen3_5_0_8b_paths_for_role(CheckpointFileRole::WeightsShard)
            .map_err(CachedQwen3_5_0_8bEngineFilesError::WeightShardsNotCached)?,
        tokenizer_path: cached_qwen3_5_0_8b_file_path(CheckpointFileRole::Tokenizer)
            .map_err(CachedQwen3_5_0_8bEngineFilesError::TokenizerNotCached)?,
    })
}
