use std::path::Path;

use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

use crate::local_checkpoint_file::LocalCheckpointFile;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalCheckpointFiles {
    pub files: Vec<LocalCheckpointFile>,
}

impl LocalCheckpointFiles {
    #[must_use]
    pub fn local_paths_for_role(&self, role: CheckpointFileRole) -> Vec<&Path> {
        self.files
            .iter()
            .filter(
                |LocalCheckpointFile {
                     checkpoint_file, ..
                 }| checkpoint_file.role == role,
            )
            .map(|LocalCheckpointFile { local_path, .. }| local_path.as_path())
            .collect()
    }
}
