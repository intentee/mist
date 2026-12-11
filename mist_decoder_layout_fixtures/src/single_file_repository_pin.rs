use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_qwen4_checkpoint_schema::constants::BF16_REFERENCE_COMMIT_SHA;
use mist_qwen4_checkpoint_schema::constants::BF16_REFERENCE_REPOSITORY_NAME;
use mist_qwen4_checkpoint_schema::constants::BF16_REFERENCE_REPOSITORY_OWNER;

#[must_use]
pub fn single_file_repository_pin(path_in_checkpoint: &'static str) -> HuggingFaceRepositoryPin {
    HuggingFaceRepositoryPin {
        repository_kind: HuggingFaceRepositoryKind::Model,
        owner: BF16_REFERENCE_REPOSITORY_OWNER,
        repository_name: BF16_REFERENCE_REPOSITORY_NAME,
        commit_sha: BF16_REFERENCE_COMMIT_SHA,
        files: vec![CheckpointFile {
            path_in_checkpoint,
            role: CheckpointFileRole::Tokenizer,
        }],
    }
}
