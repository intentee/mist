use crate::local_checkpoint_file::LocalCheckpointFile;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalCheckpointFiles {
    pub files: Vec<LocalCheckpointFile>,
}
