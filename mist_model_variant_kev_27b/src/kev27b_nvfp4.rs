use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_checkpoint_provenance_declaration::quantized_model_checkpoint::QuantizedModelCheckpoint;
use mist_decision_kev::kev_backbone::KevBackbone;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_kev_suites_pinned_dataset::kev_suites_pin::kev_suites_pin;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_kv_cache_format::Qwen3_5KvCacheFormat;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_8_27b::constants::QWEN3_8_27B_MLP_INTERMEDIATE_SIZE;
use mist_model_variant_qwen3_8_27b::qwen3_8_27b::Qwen3_8_27b;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[derive(Clone, Debug)]
pub struct Kev27bNvfp4 {
    pub source_architecture: Qwen3_5Architecture,
    pub architecture: Qwen3_5Architecture,
    pub pointer_head_layout: KevPointerHeadLayout,
    pub max_option_count: usize,
}

impl Default for Kev27bNvfp4 {
    /// The pointer width 256 is the shape of the `q` and `k` projections in the published `head.pt` of `jaredpalmer/kev-27b` at `af0e6d55`, and the 255 options per question are from its model card. The MLPs of layers 56–63 stay FP8, as `RedHatAI/Qwen3.8-27B-NVFP4` at `5dd2bd1f` quantizes the same backbone.
    fn default() -> Self {
        let qwen3_8_27b = Qwen3_8_27b::default().architecture;
        let source_architecture = Qwen3_5Architecture {
            mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
                intermediate_size: QWEN3_8_27B_MLP_INTERMEDIATE_SIZE,
                formats: Qwen3_5MlpProjectionFormats::Uniform(ProjectionFormat::Unquantized),
            }),
            lm_head: Qwen3_5LmHead::NotInModel,
            checkpoint_layout: Qwen3_5CheckpointLayout::TextModel,
            checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
                projection_formats: Qwen3_5ProjectionFormats {
                    full_attention: ProjectionFormat::Unquantized,
                    linear_attention: ProjectionFormat::Unquantized,
                    linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
                },
                ..qwen3_8_27b.checkpoint_weight_dtypes
            },
            runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
                kv_cache: Qwen3_5KvCacheFormat::Bf16,
                ..qwen3_8_27b.runtime_cache_dtypes
            },
            ..qwen3_8_27b
        };

        Self {
            architecture: Qwen3_5Architecture {
                mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
                    intermediate_size: QWEN3_8_27B_MLP_INTERMEDIATE_SIZE,
                    formats: Qwen3_5MlpProjectionFormats::ChangingAtLayer {
                        first_format: ProjectionFormat::Nvfp4(
                            Nvfp4WeightGlobalScaleForm::F32OneElement,
                        ),
                        first_layer_of_second_format: 56,
                        second_format: ProjectionFormat::Fp8E4m3PerOutputChannel,
                    },
                }),
                lm_head: Qwen3_5LmHead::NotInModel,
                checkpoint_layout: Qwen3_5CheckpointLayout::TextModel,
                runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
                    kv_cache: Qwen3_5KvCacheFormat::Fp8E4m3WithStaticScales {
                        scale_dtype: &Bf16Dtype,
                    },
                    ..qwen3_8_27b.runtime_cache_dtypes
                },
                ..qwen3_8_27b
            },
            source_architecture,
            pointer_head_layout: KevPointerHeadLayout {
                record_directory: "head",
                hidden_dimension: NonZeroUsize::MIN.saturating_add(5_119),
                pointer_dimension: NonZeroU16::MIN.saturating_add(255),
                ignored_entry_keys: &[
                    "args",
                    "base",
                    "base_revision",
                    "head_dim",
                    "holdout",
                    "init_source",
                    "interpolation",
                    "lora",
                    "option_isolation",
                    "special_embeddings",
                    "suite_sha256",
                    "temperature_fit",
                    "weights",
                    "weights_dtype",
                ],
            },
            max_option_count: 255,
        }
    }
}

impl Kev27bNvfp4 {
    #[must_use]
    pub fn source_checkpoint_pin() -> HuggingFaceRepositoryPin {
        HuggingFaceRepositoryPin {
            repository_kind: HuggingFaceRepositoryKind::Model,
            owner: "jaredpalmer",
            repository_name: "kev-27b",
            commit_sha: "af0e6d551bdc2cc724f3e9d7a8bee1cd4fb8f7bf",
            files: [
                "model-00001-of-00011.safetensors",
                "model-00002-of-00011.safetensors",
                "model-00003-of-00011.safetensors",
                "model-00004-of-00011.safetensors",
                "model-00005-of-00011.safetensors",
                "model-00006-of-00011.safetensors",
                "model-00007-of-00011.safetensors",
                "model-00008-of-00011.safetensors",
                "model-00009-of-00011.safetensors",
                "model-00010-of-00011.safetensors",
                "model-00011-of-00011.safetensors",
            ]
            .map(|path_in_checkpoint| CheckpointFile {
                path_in_checkpoint,
                role: CheckpointFileRole::WeightsShard,
            })
            .into_iter()
            .chain([
                CheckpointFile {
                    path_in_checkpoint: "head.pt",
                    role: CheckpointFileRole::DecisionHead,
                },
                CheckpointFile {
                    path_in_checkpoint: "tokenizer.json",
                    role: CheckpointFileRole::Tokenizer,
                },
            ])
            .collect(),
        }
    }
}

impl KevModelVariant for Kev27bNvfp4 {
    fn backbone(&self) -> KevBackbone<'_> {
        KevBackbone::FullWeights
    }

    fn max_option_count(&self) -> usize {
        self.max_option_count
    }

    fn pointer_head_layout(&self) -> &KevPointerHeadLayout {
        &self.pointer_head_layout
    }
}

impl ModelVariant for Kev27bNvfp4 {
    fn architecture(&self) -> &dyn ModelArchitecture {
        &self.architecture
    }

    fn checkpoint(&self) -> ModelCheckpoint<'_> {
        ModelCheckpoint::Quantized(QuantizedModelCheckpoint {
            source_pins: vec![Self::source_checkpoint_pin()],
            source_architecture: &self.source_architecture,
            records_pin: kev_suites_pin(),
            files: vec![
                CheckpointFile {
                    path_in_checkpoint: "model.safetensors",
                    role: CheckpointFileRole::WeightsShard,
                },
                CheckpointFile {
                    path_in_checkpoint: "head.pt",
                    role: CheckpointFileRole::DecisionHead,
                },
                CheckpointFile {
                    path_in_checkpoint: "tokenizer.json",
                    role: CheckpointFileRole::Tokenizer,
                },
            ],
        })
    }

    fn max_context_tokens(&self) -> u64 {
        73_728
    }

    fn served_model_id(&self) -> &'static str {
        "kev-27b-nvfp4"
    }

    fn warmup_token_text(&self) -> &'static str {
        "<|endoftext|>"
    }
}
