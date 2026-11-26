use std::path::PathBuf;

use thiserror::Error;

use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

#[derive(Debug, Error)]
pub enum CachedQwen3_5_0_8bFilePathError {
    #[error("the Qwen3.5-0.8B checkpoint files are not in the shared Hugging Face cache")]
    CheckpointFilesNotCached(#[source] HuggingFaceCacheLookupError),
    #[error(
        "the Qwen3.5-0.8B pin resolves the role {role:?} to {paths:?} instead of exactly one file"
    )]
    RoleNotExactlyOneFile {
        role: CheckpointFileRole,
        paths: Vec<PathBuf>,
    },
}
