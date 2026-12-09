use std::num::NonZeroU16;

use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_decision_decision2::decision2_head_layout::Decision2HeadLayout;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_decision_decision2::decision2_prompt_format::Decision2PromptFormat;
use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3::qwen3_attention::Qwen3Attention;
use mist_model_architecture_qwen3::qwen3_checkpoint_weight_dtypes::Qwen3CheckpointWeightDtypes;
use mist_model_variant::model_variant::ModelVariant;

#[derive(Clone, Debug)]
pub struct Decision2Kai0_6b {
    pub served_model_id: &'static str,
    pub checkpoint_pin: HuggingFaceRepositoryPin,
    pub architecture: Qwen3Architecture,
    pub prompt_format: Decision2PromptFormat,
    pub head_layout: Decision2HeadLayout,
    pub readout_temperature: f64,
}

impl Default for Decision2Kai0_6b {
    /// The backbone dimensions are from the published `backbone/config.json` of `vllm-sr/Decision-2.0-Kai-0.6B` at `cc7f30cd`, and the head dimension is `head_dim` of its `decision_config.json`; the head epsilon is the default of the `torch.nn.LayerNorm` its `decision2/_vendor/dev2model/decision_model.py` uses.
    fn default() -> Self {
        Self {
            served_model_id: "decision-2.0-kai-0.6b",
            checkpoint_pin: HuggingFaceRepositoryPin {
                repository_kind: HuggingFaceRepositoryKind::Model,
                owner: "vllm-sr",
                repository_name: "Decision-2.0-Kai-0.6B",
                commit_sha: "cc7f30cda9e7c7b28c5f71ef33f01e09385f1c4b",
                files: vec![
                    CheckpointFile {
                        path_in_checkpoint: "backbone/model.safetensors",
                        role: CheckpointFileRole::WeightsShard,
                    },
                    CheckpointFile {
                        path_in_checkpoint: "decision_head.safetensors",
                        role: CheckpointFileRole::DecisionHead,
                    },
                    CheckpointFile {
                        path_in_checkpoint: "score_bias.json",
                        role: CheckpointFileRole::ScoreBias,
                    },
                    CheckpointFile {
                        path_in_checkpoint: "tokenizer.json",
                        role: CheckpointFileRole::Tokenizer,
                    },
                ],
            },
            architecture: Qwen3Architecture {
                hidden_size: 1_024,
                intermediate_size: 3_072,
                embedding_rows: 151_936,
                layer_count: 28,
                rms_norm_epsilon: 1e-6,
                attention: Qwen3Attention {
                    query_heads: 16,
                    key_value_heads: 8,
                    head_dimension: 128,
                    rotary_position_embedding_base: 1_000_000.0,
                },
                checkpoint_weight_dtypes: Qwen3CheckpointWeightDtypes {
                    embedding: DenseFloatDtype::F32,
                    projections: &Bf16Dtype,
                    norms: &F32Dtype,
                },
                kv_cache_dtype: &Bf16Dtype,
            },
            prompt_format: Decision2PromptFormat::default(),
            head_layout: Decision2HeadLayout {
                hidden_dimension: NonZeroU16::MIN.saturating_add(1_023),
                head_dimension: NonZeroU16::MIN.saturating_add(255),
                layer_norm_epsilon: 1e-5,
                dtype: &F32Dtype,
            },
            readout_temperature: 1.0,
        }
    }
}

impl Decision2ModelVariant for Decision2Kai0_6b {
    fn head_layout(&self) -> &Decision2HeadLayout {
        &self.head_layout
    }

    fn prompt_format(&self) -> &Decision2PromptFormat {
        &self.prompt_format
    }

    fn readout_temperature(&self) -> f64 {
        self.readout_temperature
    }
}

impl ModelVariant for Decision2Kai0_6b {
    fn architecture(&self) -> &dyn ModelArchitecture {
        &self.architecture
    }

    fn checkpoint(&self) -> ModelCheckpoint<'_> {
        ModelCheckpoint::Published(vec![self.checkpoint_pin.clone()])
    }

    fn max_context_tokens(&self) -> u64 {
        8_192
    }

    fn served_model_id(&self) -> &'static str {
        self.served_model_id
    }

    fn warmup_token_text(&self) -> &'static str {
        "<|endoftext|>"
    }
}
