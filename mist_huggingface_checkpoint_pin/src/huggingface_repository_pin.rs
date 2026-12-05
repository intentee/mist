use crate::checkpoint_file::CheckpointFile;
use crate::huggingface_repository_kind::HuggingFaceRepositoryKind;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HuggingFaceRepositoryPin {
    pub repository_kind: HuggingFaceRepositoryKind,
    pub owner: &'static str,
    pub repository_name: &'static str,
    pub commit_sha: &'static str,
    pub files: Vec<CheckpointFile>,
}
