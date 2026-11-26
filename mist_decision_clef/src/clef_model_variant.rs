use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_variant::model_variant::ModelVariant;

use crate::clef_head_layout::ClefHeadLayout;

pub trait ClefModelVariant: ModelVariant {
    fn backbone_architecture(&self) -> &Qwen3_5Architecture;

    fn head_layout(&self) -> &ClefHeadLayout;
}
