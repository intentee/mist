use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3::qwen3_attention::Qwen3Attention;

use crate::tiny_cuda_qwen3_architecture::tiny_cuda_qwen3_architecture;

#[must_use]
pub fn tiny_calibration_qwen3_architecture() -> Qwen3Architecture {
    let tiny = tiny_cuda_qwen3_architecture();

    Qwen3Architecture {
        hidden_size: 64,
        intermediate_size: 128,
        attention: Qwen3Attention {
            query_heads: 2,
            head_dimension: 32,
            ..tiny.attention
        },
        ..tiny
    }
}
