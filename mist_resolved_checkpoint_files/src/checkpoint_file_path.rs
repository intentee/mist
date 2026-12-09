use std::path::PathBuf;

use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointFilePath {
    pub role: CheckpointFileRole,
    pub path: PathBuf,
}
