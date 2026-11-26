use mist_cuda_generation_server::generation_checkpoint_files::GenerationCheckpointFiles;
use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_file_path::cached_qwen3_5_0_8b_file_path;
use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_paths_for_role::cached_qwen3_5_0_8b_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

use crate::cached_qwen3_5_0_8b_generation_files_error::CachedQwen3_5_0_8bGenerationFilesError;

/// # Errors
///
/// Returns the [`CachedQwen3_5_0_8bGenerationFilesError`] of weight shards or a tokenizer that are not in the shared Hugging Face cache.
pub fn cached_qwen3_5_0_8b_generation_files()
-> Result<GenerationCheckpointFiles, CachedQwen3_5_0_8bGenerationFilesError> {
    Ok(GenerationCheckpointFiles {
        weight_shard_paths: cached_qwen3_5_0_8b_paths_for_role(CheckpointFileRole::WeightsShard)
            .map_err(CachedQwen3_5_0_8bGenerationFilesError::WeightShardsNotCached)?,
        tokenizer_path: cached_qwen3_5_0_8b_file_path(CheckpointFileRole::Tokenizer)
            .map_err(CachedQwen3_5_0_8bGenerationFilesError::TokenizerNotCached)?,
    })
}
