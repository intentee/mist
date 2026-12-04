use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;

#[test]
fn decoder_stack_kinds_that_differ_are_rejected() {
    assert!(matches!(
        QuantizationPlan::of_architectures(
            &tiny_qwen3_architecture(),
            &tiny_fp8_qwen3_5_architecture()
        ),
        Err(QuantizationPlanError::DecoderStackKindsDiffer)
    ));
}
