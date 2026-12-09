use std::path::PathBuf;

use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalCheckpointFile {
    pub checkpoint_file: CheckpointFile,
    pub local_path: PathBuf,
}
