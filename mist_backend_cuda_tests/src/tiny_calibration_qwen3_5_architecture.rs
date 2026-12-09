use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5::qwen3_5_linear_attention::Qwen3_5LinearAttention;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;

#[must_use]
pub fn tiny_calibration_qwen3_5_architecture() -> Qwen3_5Architecture {
    let tiny = tiny_cuda_qwen3_5_architecture();

    Qwen3_5Architecture {
        hidden_size: 64,
        mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
            intermediate_size: 128,
            formats: Qwen3_5MlpProjectionFormats::Uniform(ProjectionFormat::Unquantized),
        }),
        full_attention: Qwen3_5FullAttention {
            query_heads: 2,
            head_dimension: 32,
            ..tiny.full_attention
        },
        linear_attention: Qwen3_5LinearAttention {
            query_key_head_dimension: 32,
            value_head_dimension: 32,
            ..tiny.linear_attention
        },
        ..tiny
    }
}
