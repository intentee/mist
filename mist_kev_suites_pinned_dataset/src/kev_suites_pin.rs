use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;

use crate::constants::KEV_SUITES_COMMIT;
use crate::constants::KEV_SUITES_OWNER;
use crate::constants::KEV_SUITES_REPOSITORY;

#[must_use]
pub fn kev_suites_pin() -> HuggingFaceRepositoryPin {
    HuggingFaceRepositoryPin {
        repository_kind: HuggingFaceRepositoryKind::Dataset,
        owner: KEV_SUITES_OWNER,
        repository_name: KEV_SUITES_REPOSITORY,
        commit_sha: KEV_SUITES_COMMIT,
        files: vec![
            CheckpointFile {
                path_in_checkpoint: "decision-v2/train.jsonl",
                role: CheckpointFileRole::CalibrationRecords,
            },
            CheckpointFile {
                path_in_checkpoint: "decision-v2/development.jsonl",
                role: CheckpointFileRole::EvaluationRecords,
            },
        ],
    }
}
