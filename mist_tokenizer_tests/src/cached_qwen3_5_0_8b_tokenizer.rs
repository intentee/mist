use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_file_path::cached_qwen3_5_0_8b_file_path;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::cached_qwen3_5_0_8b_tokenizer_error::CachedQwen3_5_0_8bTokenizerError;

/// # Errors
///
/// Returns the [`CachedQwen3_5_0_8bTokenizerError`] of a tokenizer that is not cached exactly once or cannot be opened.
pub fn cached_qwen3_5_0_8b_tokenizer() -> Result<ModelTokenizer, CachedQwen3_5_0_8bTokenizerError> {
    cached_qwen3_5_0_8b_file_path(CheckpointFileRole::Tokenizer)
        .map_err(CachedQwen3_5_0_8bTokenizerError::TokenizerPathNotFound)
        .and_then(|path| {
            ModelTokenizer::open(&path)
                .map_err(CachedQwen3_5_0_8bTokenizerError::TokenizerUnopenable)
        })
}
