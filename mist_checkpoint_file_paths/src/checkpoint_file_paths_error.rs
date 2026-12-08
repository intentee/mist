use thiserror::Error;

use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

#[derive(Debug, Error)]
pub enum CheckpointFilePathsError {
    #[error("the checkpoint holds {file_count} files of role {role:?}, not exactly one")]
    RoleNotExactlyOneFile {
        role: CheckpointFileRole,
        file_count: usize,
    },
}
