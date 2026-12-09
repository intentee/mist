use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[must_use]
pub fn tiny_nvfp4_qwen3_5_architecture() -> Qwen3_5Architecture {
    let tiny = tiny_qwen3_5_architecture();

    Qwen3_5Architecture {
        hidden_size: 64,
        mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
            intermediate_size: 64,
            formats: Qwen3_5MlpProjectionFormats::Uniform(ProjectionFormat::Nvfp4(
                Nvfp4WeightGlobalScaleForm::F32OneElement,
            )),
        }),
        full_attention: Qwen3_5FullAttention {
            head_dimension: 32,
            ..tiny.full_attention
        },
        checkpoint_layout: Qwen3_5CheckpointLayout::TextModel,
        checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
            projection_formats: Qwen3_5ProjectionFormats {
                full_attention: ProjectionFormat::Nvfp4(Nvfp4WeightGlobalScaleForm::F32OneElement),
                linear_attention: ProjectionFormat::Unquantized,
                linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
            },
            ..tiny.checkpoint_weight_dtypes
        },
        ..tiny
    }
}
