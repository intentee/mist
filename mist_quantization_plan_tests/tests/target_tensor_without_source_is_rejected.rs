use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;
use mist_quantization_plan_tests::tiny_unquantized_qwen3_5_architecture::tiny_unquantized_qwen3_5_architecture;

#[test]
fn target_tensor_without_source_is_rejected() {
    assert!(matches!(
        QuantizationPlan::of_architectures(
            &tiny_unquantized_qwen3_5_architecture(),
            &Qwen3_5Architecture {
                lm_head: Qwen3_5LmHead::Untied,
                ..tiny_fp8_qwen3_5_architecture()
            },
        ),
        Err(QuantizationPlanError::TargetTensorWithoutSource { name }) if name == "lm_head.weight"
    ));
}
