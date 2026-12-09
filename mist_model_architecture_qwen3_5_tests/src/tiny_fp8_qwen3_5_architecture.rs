use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_kv_cache_format::Qwen3_5KvCacheFormat;
use mist_model_architecture_qwen3_5::qwen3_5_linear_attention::Qwen3_5LinearAttention;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;

#[must_use]
pub fn tiny_fp8_qwen3_5_architecture() -> Qwen3_5Architecture {
    let tiny_nvfp4 = tiny_nvfp4_qwen3_5_architecture();

    Qwen3_5Architecture {
        mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
            intermediate_size: 64,
            formats: Qwen3_5MlpProjectionFormats::ChangingAtLayer {
                first_format: ProjectionFormat::Nvfp4(Nvfp4WeightGlobalScaleForm::Bf16Scalar),
                first_layer_of_second_format: 2,
                second_format: ProjectionFormat::Fp8E4m3PerOutputChannel,
            },
        }),
        checkpoint_layout: Qwen3_5CheckpointLayout::TextModel,
        checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
            projection_formats: Qwen3_5ProjectionFormats {
                full_attention: ProjectionFormat::Fp8E4m3PerOutputChannel,
                linear_attention: ProjectionFormat::Fp8E4m3PerOutputChannel,
                linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
            },
            ..tiny_nvfp4.checkpoint_weight_dtypes
        },
        linear_attention: Qwen3_5LinearAttention {
            value_head_dimension: 8,
            ..tiny_nvfp4.linear_attention
        },
        runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
            kv_cache: Qwen3_5KvCacheFormat::Fp8E4m3WithStaticScales {
                scale_dtype: &Bf16Dtype,
            },
            ..tiny_nvfp4.runtime_cache_dtypes
        },
        ..tiny_nvfp4
    }
}
