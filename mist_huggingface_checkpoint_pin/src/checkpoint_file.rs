use crate::checkpoint_file_role::CheckpointFileRole;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckpointFile {
    pub path_in_repository: &'static str,
    pub role: CheckpointFileRole,
}
