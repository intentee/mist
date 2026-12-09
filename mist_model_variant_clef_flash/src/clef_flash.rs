use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_decision_clef::clef_head_layout::ClefHeadLayout;
use mist_decision_clef::clef_model_variant::ClefModelVariant;
use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5::qwen3_5_layer_layout::Qwen3_5LayerLayout;
use mist_model_architecture_qwen3_5::qwen3_5_linear_attention::Qwen3_5LinearAttention;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_rotary_position_embedding::Qwen3_5RotaryPositionEmbedding;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_architecture_qwen3_5::qwen3_5_vision_encoder::Qwen3_5VisionEncoder;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[derive(Clone, Debug)]
pub struct ClefFlash {
    pub served_model_id: &'static str,
    pub checkpoint_pin: HuggingFaceRepositoryPin,
    pub architecture: Qwen3_5Architecture,
    pub head_layout: ClefHeadLayout,
}

impl Default for ClefFlash {
    /// The backbone dimensions are from the text and vision configs of the published `config.json` of `Cloudflare/clef-flash` at `22b75507`, and the head layout from its `joint_head_config.json`; the head epsilon is the default of the `torch.nn.LayerNorm` its `joint_schema_model.py` uses.
    fn default() -> Self {
        let weights_shard = |path_in_checkpoint| CheckpointFile {
            path_in_checkpoint,
            role: CheckpointFileRole::WeightsShard,
        };

        Self {
            served_model_id: "clef-flash",
            checkpoint_pin: HuggingFaceRepositoryPin {
                repository_kind: HuggingFaceRepositoryKind::Model,
                owner: "Cloudflare",
                repository_name: "clef-flash",
                commit_sha: "22b75507981345858dd152fbd9a6f8c0c4068b0a",
                files: vec![
                    weights_shard("model-00001-of-00004.safetensors"),
                    weights_shard("model-00002-of-00004.safetensors"),
                    weights_shard("model-00003-of-00004.safetensors"),
                    weights_shard("model-00004-of-00004.safetensors"),
                    CheckpointFile {
                        path_in_checkpoint: "joint_head.safetensors",
                        role: CheckpointFileRole::DecisionHead,
                    },
                    CheckpointFile {
                        path_in_checkpoint: "tokenizer.json",
                        role: CheckpointFileRole::Tokenizer,
                    },
                ],
            },
            architecture: Qwen3_5Architecture {
                hidden_size: 4_096,
                mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
                    intermediate_size: 12_288,
                    formats: Qwen3_5MlpProjectionFormats::Uniform(ProjectionFormat::Unquantized),
                }),
                embedding_rows: 248_320,
                lm_head: Qwen3_5LmHead::Untied,
                rms_norm_epsilon: 1e-6,
                layer_layout: Qwen3_5LayerLayout {
                    layer_count: 32,
                    full_attention_interval: NonZeroUsize::MIN.saturating_add(3),
                },
                full_attention: Qwen3_5FullAttention {
                    query_heads: 16,
                    key_value_heads: 4,
                    head_dimension: 256,
                    rotary_position_embedding: Qwen3_5RotaryPositionEmbedding {
                        base: 10_000_000.0,
                        rotated_dimensions_per_head: 64,
                    },
                },
                linear_attention: Qwen3_5LinearAttention {
                    query_key_heads: 16,
                    value_heads: 32,
                    query_key_head_dimension: 128,
                    value_head_dimension: 128,
                    convolution_kernel_size: 4,
                },
                checkpoint_layout:
                    Qwen3_5CheckpointLayout::ConditionalGenerationWithoutMultiTokenPrediction {
                        vision_encoder: Qwen3_5VisionEncoder {
                            block_count: 27,
                            hidden_size: 1_152,
                            intermediate_size: 4_304,
                            input_channels: 3,
                            temporal_patch_size: 2,
                            patch_size: 16,
                            position_embedding_count: 2_304,
                            spatial_merge_size: 2,
                        },
                        ignored_tensor_dtype: &Bf16Dtype,
                    },
                checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
                    embedding: DenseFloatDtype::Bf16,
                    projections: &Bf16Dtype,
                    projection_formats: Qwen3_5ProjectionFormats {
                        full_attention: ProjectionFormat::Unquantized,
                        linear_attention: ProjectionFormat::Unquantized,
                        linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
                    },
                    norms: &Bf16Dtype,
                    convolution: &Bf16Dtype,
                    linear_attention_a_log: &Bf16Dtype,
                    linear_attention_dt_bias: &Bf16Dtype,
                    linear_attention_gated_norm: &Bf16Dtype,
                },
                ..Qwen3_5_0_8b::default().architecture
            },
            head_layout: ClefHeadLayout {
                hidden_dimension: NonZeroU16::MIN.saturating_add(4_095),
                width: NonZeroU16::MIN.saturating_add(1_023),
                evidence_routing_layer_count: 2,
                field_decoder_layer_count: 4,
                attention_head_count: NonZeroU16::MIN.saturating_add(15),
                feedforward_width: NonZeroU16::MIN.saturating_add(4_095),
                layer_norm_epsilon: 1e-5,
                dtype: &Bf16Dtype,
            },
        }
    }
}

impl ClefModelVariant for ClefFlash {
    fn backbone_architecture(&self) -> &Qwen3_5Architecture {
        &self.architecture
    }

    fn head_layout(&self) -> &ClefHeadLayout {
        &self.head_layout
    }
}

impl ModelVariant for ClefFlash {
    fn architecture(&self) -> &dyn ModelArchitecture {
        &self.architecture
    }

    fn checkpoint(&self) -> ModelCheckpoint<'_> {
        ModelCheckpoint::Published(vec![self.checkpoint_pin.clone()])
    }

    fn max_context_tokens(&self) -> u64 {
        16_384
    }

    fn served_model_id(&self) -> &'static str {
        self.served_model_id
    }

    fn warmup_token_text(&self) -> &'static str {
        "<|endoftext|>"
    }
}
