use std::path::PathBuf;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StagedFileCopy {
    pub source_path: PathBuf,
    pub path_in_directory: PathBuf,
}
