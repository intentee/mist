use std::path::PathBuf;

use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointFilePath {
    pub role: CheckpointFileRole,
    pub path: PathBuf,
}
