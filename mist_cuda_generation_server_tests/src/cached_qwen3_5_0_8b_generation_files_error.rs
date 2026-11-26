use thiserror::Error;

use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_file_path_error::CachedQwen3_5_0_8bFilePathError;

#[derive(Debug, Error)]
pub enum CachedQwen3_5_0_8bGenerationFilesError {
    #[error("the weight shards of Qwen3.5-0.8B are not cached")]
    WeightShardsNotCached(#[source] HuggingFaceCacheLookupError),
    #[error("the tokenizer of Qwen3.5-0.8B is not cached as exactly one file")]
    TokenizerNotCached(#[source] CachedQwen3_5_0_8bFilePathError),
}
