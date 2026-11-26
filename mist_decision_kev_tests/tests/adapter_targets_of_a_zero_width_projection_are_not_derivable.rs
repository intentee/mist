use std::num::NonZeroU16;

use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_lora_layout::KevLoraLayout;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn adapter_targets_of_a_zero_width_projection_are_not_derivable() {
    assert!(matches!(
        KevLoraLayout {
            rank: NonZeroU16::MIN,
            alpha: 2.0,
            dtype: &F32Dtype,
        }
        .lora_adapter_layout(&Qwen3_5Architecture {
            intermediate_size: 0,
            ..tiny_qwen3_5_architecture()
        }),
        Err(KevError::LoraTargetsNotDerivable)
    ));
}
