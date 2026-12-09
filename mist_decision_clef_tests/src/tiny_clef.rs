use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_decision_clef::clef_head_layout::ClefHeadLayout;
use mist_decision_clef::clef_model_variant::ClefModelVariant;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_variant::model_variant::ModelVariant;
use mist_serving_capacity_plan_tests::tiny_byte_level_backend_profile::tiny_byte_level_backend_profile;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;

use crate::tiny_clef_head_layout::tiny_clef_head_layout;
use crate::tiny_untied_byte_level_architecture::tiny_untied_byte_level_architecture;

#[derive(Clone, Debug)]
pub struct TinyClef {
    pub architecture: Qwen3_5Architecture,
    pub head_layout: ClefHeadLayout,
}

impl Default for TinyClef {
    fn default() -> Self {
        Self {
            architecture: tiny_untied_byte_level_architecture(),
            head_layout: tiny_clef_head_layout(),
        }
    }
}

impl ClefModelVariant for TinyClef {
    fn backbone_architecture(&self) -> &Qwen3_5Architecture {
        &self.architecture
    }

    fn head_layout(&self) -> &ClefHeadLayout {
        &self.head_layout
    }
}

impl ModelVariant for TinyClef {
    fn architecture(&self) -> &dyn ModelArchitecture {
        &self.architecture
    }

    fn checkpoint(&self) -> ModelCheckpoint<'_> {
        ModelCheckpoint::Published(Vec::new())
    }

    fn max_context_tokens(&self) -> u64 {
        tiny_byte_level_capacity_plan()
            .max_kv_pages_per_sequence
            .saturating_mul(tiny_byte_level_backend_profile().tokens_per_kv_page.get())
    }

    fn served_model_id(&self) -> &'static str {
        "tiny-clef"
    }

    fn warmup_token_text(&self) -> &'static str {
        "<|endoftext|>"
    }
}
