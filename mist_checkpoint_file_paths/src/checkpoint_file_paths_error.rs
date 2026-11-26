use thiserror::Error;

use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

#[derive(Debug, Error)]
pub enum CheckpointFilePathsError {
    #[error("the checkpoint of the model is not in the Hugging Face cache; run `mist fetch` first")]
    CheckpointNotCached(#[source] HuggingFaceCacheLookupError),
    #[error("the checkpoint holds {file_count} files of role {role:?}, not exactly one")]
    RoleNotExactlyOneFile {
        role: CheckpointFileRole,
        file_count: usize,
    },
}
