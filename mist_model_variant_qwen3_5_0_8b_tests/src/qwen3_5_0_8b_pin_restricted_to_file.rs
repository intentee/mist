use mist_huggingface_checkpoint_pin::checkpoint_file::CheckpointFile;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_checkpoint_pin::huggingface_checkpoint_pin::HuggingFaceCheckpointPin;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[must_use]
pub fn qwen3_5_0_8b_pin_restricted_to_file(
    path_in_checkpoint: &'static str,
) -> HuggingFaceCheckpointPin {
    HuggingFaceCheckpointPin {
        files: vec![CheckpointFile {
            path_in_checkpoint,
            role: CheckpointFileRole::WeightsShard,
        }],
        ..Qwen3_5_0_8b::checkpoint_pin()
    }
}
