use std::iter;

use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;

use crate::constants::NVFP4_COMMIT_SHA;
use crate::constants::NVFP4_REPOSITORY_NAME;
use crate::constants::NVFP4_REPOSITORY_OWNER;
use crate::constants::NVFP4_SHARD_PATHS;
use crate::constants::TOKENIZER_PATH_IN_CHECKPOINT;

#[must_use]
pub fn qwen4_nvfp4_repository_pin() -> HuggingFaceRepositoryPin {
    HuggingFaceRepositoryPin {
        repository_kind: HuggingFaceRepositoryKind::Model,
        owner: NVFP4_REPOSITORY_OWNER,
        repository_name: NVFP4_REPOSITORY_NAME,
        commit_sha: NVFP4_COMMIT_SHA,
        files: NVFP4_SHARD_PATHS
            .into_iter()
            .map(|path_in_checkpoint| CheckpointFile {
                path_in_checkpoint,
                role: CheckpointFileRole::WeightsShard,
            })
            .chain(iter::once(CheckpointFile {
                path_in_checkpoint: TOKENIZER_PATH_IN_CHECKPOINT,
                role: CheckpointFileRole::Tokenizer,
            }))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
    use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;

    use super::qwen4_nvfp4_repository_pin;

    #[test]
    fn nvfp4_pin_declares_eleven_weight_shards_and_one_tokenizer() {
        let pin = qwen4_nvfp4_repository_pin();
        let shard_count = pin
            .files
            .iter()
            .filter(|CheckpointFile { role, .. }| *role == CheckpointFileRole::WeightsShard)
            .count();
        let tokenizer_count = pin
            .files
            .iter()
            .filter(|CheckpointFile { role, .. }| *role == CheckpointFileRole::Tokenizer)
            .count();

        assert_eq!([shard_count, tokenizer_count], [11, 1]);
    }
}
