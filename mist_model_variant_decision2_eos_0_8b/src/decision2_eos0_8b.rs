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
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[derive(Clone, Debug)]
pub struct Decision2Eos0_8b {
    pub served_model_id: &'static str,
    pub checkpoint_pin: HuggingFaceRepositoryPin,
    pub architecture: Qwen3_5Architecture,
    pub prompt_format: Decision2PromptFormat,
    pub head_layout: Decision2HeadLayout,
    pub readout_temperature: f64,
}

impl Default for Decision2Eos0_8b {
    /// The head dimension is `head_dim` of the published `decision_config.json` of `vllm-sr/Decision-2.0-Eos-0.8B` at `52cad37e`; the head epsilon is the default of the `torch.nn.LayerNorm` its `decision2/_vendor/dev2model/decision_model.py` uses.
    fn default() -> Self {
        Self {
            served_model_id: "decision-2.0-eos-0.8b",
            checkpoint_pin: HuggingFaceRepositoryPin {
                repository_kind: HuggingFaceRepositoryKind::Model,
                owner: "vllm-sr",
                repository_name: "Decision-2.0-Eos-0.8B",
                commit_sha: "52cad37ef21f598302fe964cbfa164739cb965d5",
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
                        path_in_checkpoint: "tokenizer.json",
                        role: CheckpointFileRole::Tokenizer,
                    },
                ],
            },
            architecture: Qwen3_5Architecture {
                checkpoint_layout: Qwen3_5CheckpointLayout::TextModel,
                checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
                    embedding: DenseFloatDtype::F32,
                    projections: &Bf16Dtype,
                    projection_formats: Qwen3_5ProjectionFormats {
                        full_attention: ProjectionFormat::Unquantized,
                        linear_attention: ProjectionFormat::Unquantized,
                        linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
                    },
                    norms: &F32Dtype,
                    convolution: &F32Dtype,
                    linear_attention_a_log: &F32Dtype,
                    linear_attention_dt_bias: &F32Dtype,
                    linear_attention_gated_norm: &F32Dtype,
                },
                ..Qwen3_5_0_8b::default().architecture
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

impl Decision2ModelVariant for Decision2Eos0_8b {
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

impl ModelVariant for Decision2Eos0_8b {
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
