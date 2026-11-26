use std::path::PathBuf;

use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

use crate::cached_paths_for_role::cached_paths_for_role;

/// # Errors
///
/// Returns the [`HuggingFaceCacheLookupError`] of a published checkpoint that is not in the shared Hugging Face cache.
pub fn cached_qwen3_5_0_8b_paths_for_role(
    role: CheckpointFileRole,
) -> Result<Vec<PathBuf>, HuggingFaceCacheLookupError> {
    cached_paths_for_role(&Qwen3_5_0_8b::checkpoint_pin(), role)
}
