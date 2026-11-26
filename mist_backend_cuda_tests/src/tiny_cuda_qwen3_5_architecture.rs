use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[must_use]
pub fn tiny_cuda_qwen3_5_architecture() -> Qwen3_5Architecture {
    let tiny = tiny_qwen3_5_architecture();

    Qwen3_5Architecture {
        full_attention: Qwen3_5FullAttention {
            head_dimension: 32,
            ..tiny.full_attention
        },
        ..tiny
    }
}
