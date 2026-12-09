use crate::checkpoint_file_role::CheckpointFileRole;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckpointFile {
    pub path_in_checkpoint: &'static str,
    pub role: CheckpointFileRole,
}
