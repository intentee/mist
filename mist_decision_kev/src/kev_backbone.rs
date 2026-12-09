use mist_lora_adapter_declaration::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;

#[derive(Clone, Copy, Debug)]
pub enum KevBackbone<'variant> {
    FullWeights,
    LoraAdapted {
        base_architecture: &'variant Qwen3_5Architecture,
        lora_layout: &'variant LoraAdapterLayout,
    },
}
