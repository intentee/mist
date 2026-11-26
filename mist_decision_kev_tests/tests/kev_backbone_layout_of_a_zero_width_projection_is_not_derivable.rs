use std::num::NonZeroU32;

use mist_decision_kev::kev_backbone_layout::KevBackboneLayout;
use mist_decision_kev::kev_error::KevError;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn kev_backbone_layout_of_a_zero_width_projection_is_not_derivable() {
    assert!(matches!(
        KevBackboneLayout::new(
            &Qwen3_5Architecture {
                intermediate_size: 0,
                ..tiny_qwen3_5_architecture()
            },
            &LoraAdapterLayout::new(NonZeroU32::MIN, 2.0, &F32Dtype),
        ),
        Err(KevError::DecoderLayoutNotDerivable)
    ));
}
