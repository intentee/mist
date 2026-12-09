use std::num::NonZeroUsize;

use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5::qwen3_5_kv_cache_format::Qwen3_5KvCacheFormat;
use mist_model_architecture_qwen3_5::qwen3_5_layer_layout::Qwen3_5LayerLayout;
use mist_model_architecture_qwen3_5::qwen3_5_linear_attention::Qwen3_5LinearAttention;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_rotary_position_embedding::Qwen3_5RotaryPositionEmbedding;
use mist_model_architecture_qwen3_5::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_architecture_qwen3_5::qwen3_5_vision_encoder::Qwen3_5VisionEncoder;
use mist_model_variant::end_of_generation_token_texts::EndOfGenerationTokenTexts;
use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_model_variant::model_variant::ModelVariant;
use mist_qwen_chat_template_variant::qwen_chat_dialect::QwenChatDialect;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::constants::QWEN3_8_27B_MLP_INTERMEDIATE_SIZE;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3_8_27b {
    pub architecture: Qwen3_5Architecture,
}

impl Default for Qwen3_8_27b {
    /// Every dimension is from the text and vision configs of the published `config.json` of `RedHatAI/Qwen3.8-27B-NVFP4` at `5dd2bd1f`. Its `quantization_config` keeps the MLPs of layers 56–63 in FP8, hence `first_layer_of_second_format`; `rotated_dimensions_per_head` is its `partial_rotary_factor` 0.25 of `head_dim` 256.
    fn default() -> Self {
        Self {
            architecture: Qwen3_5Architecture {
                hidden_size: 5_120,
                mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
                    intermediate_size: QWEN3_8_27B_MLP_INTERMEDIATE_SIZE,
                    formats: Qwen3_5MlpProjectionFormats::ChangingAtLayer {
                        first_format: ProjectionFormat::Nvfp4(
                            Nvfp4WeightGlobalScaleForm::Bf16Scalar,
                        ),
                        first_layer_of_second_format: 56,
                        second_format: ProjectionFormat::Fp8E4m3PerOutputChannel,
                    },
                }),
                embedding_rows: 248_320,
                lm_head: Qwen3_5LmHead::Untied,
                rms_norm_epsilon: 1e-6,
                layer_layout: Qwen3_5LayerLayout {
                    layer_count: 64,
                    full_attention_interval: NonZeroUsize::MIN.saturating_add(3),
                },
                full_attention: Qwen3_5FullAttention {
                    query_heads: 24,
                    key_value_heads: 4,
                    head_dimension: 256,
                    rotary_position_embedding: Qwen3_5RotaryPositionEmbedding {
                        base: 10_000_000.0,
                        rotated_dimensions_per_head: 64,
                    },
                },
                linear_attention: Qwen3_5LinearAttention {
                    query_key_heads: 16,
                    value_heads: 48,
                    query_key_head_dimension: 128,
                    value_head_dimension: 128,
                    convolution_kernel_size: 4,
                },
                checkpoint_layout:
                    Qwen3_5CheckpointLayout::ConditionalGenerationWithoutMultiTokenPrediction {
                        vision_encoder: Self::vision_encoder(),
                        ignored_tensor_dtype: &Bf16Dtype,
                    },
                checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
                    embedding: DenseFloatDtype::Bf16,
                    projections: &Bf16Dtype,
                    projection_formats: Qwen3_5ProjectionFormats {
                        full_attention: ProjectionFormat::Fp8E4m3PerOutputChannel,
                        linear_attention: ProjectionFormat::Fp8E4m3PerOutputChannel,
                        linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
                    },
                    norms: &Bf16Dtype,
                    convolution: &Bf16Dtype,
                    linear_attention_a_log: &Bf16Dtype,
                    linear_attention_dt_bias: &Bf16Dtype,
                    linear_attention_gated_norm: &Bf16Dtype,
                },
                runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
                    kv_cache: Qwen3_5KvCacheFormat::Fp8E4m3WithStaticScales {
                        scale_dtype: &Bf16Dtype,
                    },
                    convolution_state: &F32Dtype,
                    delta_rule_state: &F32Dtype,
                },
            },
        }
    }
}

impl Qwen3_8_27b {
    #[must_use]
    pub fn checkpoint_pin() -> HuggingFaceRepositoryPin {
        HuggingFaceRepositoryPin {
            repository_kind: HuggingFaceRepositoryKind::Model,
            owner: "RedHatAI",
            repository_name: "Qwen3.8-27B-NVFP4",
            commit_sha: "5dd2bd1fffbfced02b863d69542514509c312b10",
            files: vec![
                CheckpointFile {
                    path_in_checkpoint: "model-00001-of-00002.safetensors",
                    role: CheckpointFileRole::WeightsShard,
                },
                CheckpointFile {
                    path_in_checkpoint: "model-00002-of-00002.safetensors",
                    role: CheckpointFileRole::WeightsShard,
                },
                CheckpointFile {
                    path_in_checkpoint: "tokenizer.json",
                    role: CheckpointFileRole::Tokenizer,
                },
            ],
        }
    }

    #[must_use]
    pub const fn vision_encoder() -> Qwen3_5VisionEncoder {
        Qwen3_5VisionEncoder {
            block_count: 27,
            hidden_size: 1_152,
            intermediate_size: 4_304,
            input_channels: 3,
            temporal_patch_size: 2,
            patch_size: 16,
            position_embedding_count: 2_304,
            spatial_merge_size: 2,
        }
    }
}

impl GenerationModelVariant for Qwen3_8_27b {
    fn chat_dialect(&self) -> QwenChatDialect {
        QwenChatDialect::Qwen3_8
    }

    /// The `eos_token` of the published `tokenizer_config.json` of `RedHatAI/Qwen3.8-27B-NVFP4` at `5dd2bd1f`, and the further of the `eos_token_id`s 248046 and 248044 of its `generation_config.json`.
    fn end_of_generation_token_texts(&self) -> EndOfGenerationTokenTexts {
        EndOfGenerationTokenTexts {
            eos_token: "<|im_end|>",
            further_tokens: &["<|endoftext|>"],
        }
    }
}

impl ModelVariant for Qwen3_8_27b {
    fn architecture(&self) -> &dyn ModelArchitecture {
        &self.architecture
    }

    fn checkpoint(&self) -> ModelCheckpoint<'_> {
        ModelCheckpoint::Published(vec![Self::checkpoint_pin()])
    }

    fn max_context_tokens(&self) -> u64 {
        262_144
    }

    fn served_model_id(&self) -> &'static str {
        "qwen3.8-27b"
    }

    fn warmup_token_text(&self) -> &'static str {
        "<|endoftext|>"
    }
}
