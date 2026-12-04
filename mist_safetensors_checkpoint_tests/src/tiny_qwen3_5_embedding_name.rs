use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[must_use]
pub fn tiny_qwen3_5_embedding_name() -> String {
    Qwen3_5TensorName::EmbedTokens.checkpoint_name(&tiny_qwen3_5_architecture().checkpoint_layout)
}
