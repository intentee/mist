use crate::checkpoint_file::CheckpointFile;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HuggingFaceCheckpointPin {
    pub owner: &'static str,
    pub repository_name: &'static str,
    pub commit_sha: &'static str,
    pub files: Vec<CheckpointFile>,
}
