use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_kv_cache_format::Qwen3_5KvCacheFormat;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[must_use]
pub fn tiny_unquantized_qwen3_5_architecture() -> Qwen3_5Architecture {
    let quantized = tiny_fp8_qwen3_5_architecture();

    Qwen3_5Architecture {
        mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
            intermediate_size: 64,
            formats: Qwen3_5MlpProjectionFormats::Uniform(ProjectionFormat::Unquantized),
        }),
        checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
            projection_formats: Qwen3_5ProjectionFormats {
                full_attention: ProjectionFormat::Unquantized,
                linear_attention: ProjectionFormat::Unquantized,
                linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
            },
            ..quantized.checkpoint_weight_dtypes
        },
        runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
            kv_cache: Qwen3_5KvCacheFormat::Bf16,
            ..quantized.runtime_cache_dtypes
        },
        ..quantized
    }
}
