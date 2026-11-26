use std::path::PathBuf;

use mist_huggingface_cache_lookup::huggingface_cache_lookup::HuggingFaceCacheLookup;
use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_checkpoint_pin::huggingface_checkpoint_pin::HuggingFaceCheckpointPin;

/// # Errors
///
/// Returns the [`HuggingFaceCacheLookupError`] of a pinned checkpoint that is not in the shared Hugging Face cache.
pub fn cached_paths_for_role(
    checkpoint_pin: &HuggingFaceCheckpointPin,
    role: CheckpointFileRole,
) -> Result<Vec<PathBuf>, HuggingFaceCacheLookupError> {
    HuggingFaceCacheLookup::default()
        .find_cached_checkpoint_files(checkpoint_pin)
        .map(|checkpoint_files| {
            checkpoint_files
                .local_paths_for_role(role)
                .into_iter()
                .map(PathBuf::from)
                .collect()
        })
}
