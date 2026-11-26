use thiserror::Error;

use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_file_path_error::CachedQwen3_5_0_8bFilePathError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum CachedQwen3_5_0_8bTokenizerError {
    #[error("the cached Qwen3.5-0.8B tokenizer file cannot be found")]
    TokenizerPathNotFound(#[source] CachedQwen3_5_0_8bFilePathError),
    #[error("the cached Qwen3.5-0.8B tokenizer cannot be opened")]
    TokenizerUnopenable(#[source] TokenizerError),
}
