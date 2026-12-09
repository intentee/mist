use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_kv_cache_format::Qwen3_5KvCacheFormat;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_variant::model_variant::ModelVariant;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::constants::TINY_QUANTIZATION_MAX_CONTEXT_TOKENS;
use crate::tiny_quantization_source_architecture::tiny_quantization_source_architecture;

#[derive(Clone, Copy, Debug)]
pub struct TinyQuantizationTarget {
    pub architecture: Qwen3_5Architecture,
}

impl Default for TinyQuantizationTarget {
    fn default() -> Self {
        let source = tiny_quantization_source_architecture();

        Self {
            architecture: Qwen3_5Architecture {
                mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
                    intermediate_size: 128,
                    formats: Qwen3_5MlpProjectionFormats::Uniform(ProjectionFormat::Nvfp4(
                        Nvfp4WeightGlobalScaleForm::F32OneElement,
                    )),
                }),
                checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
                    projection_formats: Qwen3_5ProjectionFormats {
                        full_attention: ProjectionFormat::Fp8E4m3PerOutputChannel,
                        linear_attention: ProjectionFormat::Fp8E4m3PerOutputChannel,
                        linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
                    },
                    ..source.checkpoint_weight_dtypes
                },
                runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
                    kv_cache: Qwen3_5KvCacheFormat::Fp8E4m3WithStaticScales {
                        scale_dtype: &Bf16Dtype,
                    },
                    ..source.runtime_cache_dtypes
                },
                ..source
            },
        }
    }
}

impl ModelVariant for TinyQuantizationTarget {
    fn architecture(&self) -> &dyn ModelArchitecture {
        &self.architecture
    }

    fn checkpoint(&self) -> ModelCheckpoint<'_> {
        ModelCheckpoint::Published(Vec::new())
    }

    fn max_context_tokens(&self) -> u64 {
        TINY_QUANTIZATION_MAX_CONTEXT_TOKENS
    }

    fn served_model_id(&self) -> &'static str {
        "tiny-quantization-target"
    }

    fn warmup_token_text(&self) -> &'static str {
        "<|endoftext|>"
    }
}
