use std::path::PathBuf;

use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

use crate::cached_qwen3_5_0_8b_file_path_error::CachedQwen3_5_0_8bFilePathError;
use crate::cached_qwen3_5_0_8b_paths_for_role::cached_qwen3_5_0_8b_paths_for_role;

/// # Errors
///
/// Returns the [`CachedQwen3_5_0_8bFilePathError`] of a role that is not cached as exactly one file.
pub fn cached_qwen3_5_0_8b_file_path(
    role: CheckpointFileRole,
) -> Result<PathBuf, CachedQwen3_5_0_8bFilePathError> {
    cached_qwen3_5_0_8b_paths_for_role(role)
        .map_err(CachedQwen3_5_0_8bFilePathError::CheckpointFilesNotCached)
        .and_then(|paths| {
            <[PathBuf; 1]>::try_from(paths)
                .map(|[path]| path)
                .map_err(
                    |paths| CachedQwen3_5_0_8bFilePathError::RoleNotExactlyOneFile { role, paths },
                )
        })
}
