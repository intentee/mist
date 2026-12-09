use std::num::NonZeroU16;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_decision_kev::kev_backbone::KevBackbone;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_lora_adapter_declaration::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[derive(Clone, Debug)]
pub struct Kev0_8b {
    pub served_model_id: &'static str,
    pub base_checkpoint_pin: HuggingFaceRepositoryPin,
    pub kev_checkpoint_pin: HuggingFaceRepositoryPin,
    pub architecture: Qwen3_5Architecture,
    pub lora_layout: LoraAdapterLayout,
    pub pointer_head_layout: KevPointerHeadLayout,
    pub max_option_count: usize,
}

impl Default for Kev0_8b {
    /// The adapter rank 16 and alpha 32 are from the published `adapter_config.json` of `jaredpalmer/kev-0.8b` at `788ddbdd`, the pointer width from `head_dim` of its `training_config.json`, and the 255 options per question from its model card.
    fn default() -> Self {
        Self {
            served_model_id: "kev-0.8b",
            base_checkpoint_pin: HuggingFaceRepositoryPin {
                repository_kind: HuggingFaceRepositoryKind::Model,
                owner: "Qwen",
                repository_name: "Qwen3.5-0.8B-Base",
                commit_sha: "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
                files: vec![CheckpointFile {
                    path_in_checkpoint: "model.safetensors-00001-of-00001.safetensors",
                    role: CheckpointFileRole::WeightsShard,
                }],
            },
            kev_checkpoint_pin: HuggingFaceRepositoryPin {
                repository_kind: HuggingFaceRepositoryKind::Model,
                owner: "jaredpalmer",
                repository_name: "kev-0.8b",
                commit_sha: "788ddbdd65715bb03a56788c822f6c632c9a551d",
                files: vec![
                    CheckpointFile {
                        path_in_checkpoint: "adapter_model.safetensors",
                        role: CheckpointFileRole::LoraAdapterShard,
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
            },
            architecture: Qwen3_5_0_8b::default().architecture,
            lora_layout: LoraAdapterLayout::new(
                NonZeroU32::MIN.saturating_add(15),
                32.0,
                &F32Dtype,
            ),
            pointer_head_layout: KevPointerHeadLayout {
                record_directory: "head",
                hidden_dimension: NonZeroUsize::MIN.saturating_add(1023),
                pointer_dimension: NonZeroU16::MIN.saturating_add(255),
                ignored_entry_keys: &[
                    "args",
                    "base",
                    "base_revision",
                    "head_dim",
                    "holdout",
                    "init_source",
                    "lora",
                    "lora_placement",
                    "option_isolation",
                    "special_embeddings",
                    "suite_sha256",
                    "temperature_fit",
                    "weights_dtype",
                ],
            },
            max_option_count: 255,
        }
    }
}

impl KevModelVariant for Kev0_8b {
    fn backbone(&self) -> KevBackbone<'_> {
        KevBackbone::LoraAdapted {
            base_architecture: &self.architecture,
            lora_layout: &self.lora_layout,
        }
    }

    fn max_option_count(&self) -> usize {
        self.max_option_count
    }

    fn pointer_head_layout(&self) -> &KevPointerHeadLayout {
        &self.pointer_head_layout
    }
}

impl ModelVariant for Kev0_8b {
    fn architecture(&self) -> &dyn ModelArchitecture {
        &self.architecture
    }

    fn checkpoint(&self) -> ModelCheckpoint<'_> {
        ModelCheckpoint::Published(vec![
            self.base_checkpoint_pin.clone(),
            self.kev_checkpoint_pin.clone(),
        ])
    }

    fn max_context_tokens(&self) -> u64 {
        73_728
    }

    fn served_model_id(&self) -> &'static str {
        self.served_model_id
    }

    fn warmup_token_text(&self) -> &'static str {
        "<|endoftext|>"
    }
}
