use std::path::PathBuf;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CheckpointLocation {
    Directory(PathBuf),
    HuggingFaceCache,
}
