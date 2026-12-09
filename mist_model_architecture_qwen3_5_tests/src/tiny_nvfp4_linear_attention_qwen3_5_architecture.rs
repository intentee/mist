use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_linear_attention::Qwen3_5LinearAttention;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;

#[must_use]
pub fn tiny_nvfp4_linear_attention_qwen3_5_architecture() -> Qwen3_5Architecture {
    let tiny_nvfp4 = tiny_nvfp4_qwen3_5_architecture();

    Qwen3_5Architecture {
        checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
            projection_formats: Qwen3_5ProjectionFormats {
                linear_attention: ProjectionFormat::Nvfp4(
                    Nvfp4WeightGlobalScaleForm::F32OneElement,
                ),
                ..tiny_nvfp4.checkpoint_weight_dtypes.projection_formats
            },
            ..tiny_nvfp4.checkpoint_weight_dtypes
        },
        linear_attention: Qwen3_5LinearAttention {
            value_head_dimension: 32,
            ..tiny_nvfp4.linear_attention
        },
        ..tiny_nvfp4
    }
}
