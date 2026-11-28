use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3::qwen3_attention::Qwen3Attention;
use mist_model_architecture_qwen3::qwen3_checkpoint_weight_dtypes::Qwen3CheckpointWeightDtypes;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;

#[must_use]
pub fn tiny_cuda_qwen3_architecture() -> Qwen3Architecture {
    let tiny = tiny_qwen3_architecture();

    Qwen3Architecture {
        attention: Qwen3Attention {
            head_dimension: 32,
            ..tiny.attention
        },
        checkpoint_weight_dtypes: Qwen3CheckpointWeightDtypes {
            embedding: DenseFloatDtype::Bf16,
            ..tiny.checkpoint_weight_dtypes
        },
        ..tiny
    }
}
