use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_variant::model_variant::ModelVariant;

use crate::kev_pointer_head_layout::KevPointerHeadLayout;

pub trait KevModelVariant: ModelVariant {
    fn backbone_architecture(&self) -> &Qwen3_5Architecture;

    fn lora_layout(&self) -> &LoraAdapterLayout;

    fn max_option_count(&self) -> usize;

    fn pointer_head_layout(&self) -> &KevPointerHeadLayout;
}
