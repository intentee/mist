use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[must_use]
pub fn qwen3_5_0_8b_pin_restricted_to_file(
    path_in_checkpoint: &'static str,
) -> HuggingFaceRepositoryPin {
    HuggingFaceRepositoryPin {
        files: vec![CheckpointFile {
            path_in_checkpoint,
            role: CheckpointFileRole::WeightsShard,
        }],
        ..Qwen3_5_0_8b::checkpoint_pin()
    }
}
