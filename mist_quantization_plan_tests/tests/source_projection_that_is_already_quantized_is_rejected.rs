use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;

#[test]
fn source_projection_that_is_already_quantized_is_rejected() {
    assert!(matches!(
        QuantizationPlan::of_architectures(
            &tiny_fp8_qwen3_5_architecture(),
            &tiny_fp8_qwen3_5_architecture(),
        ),
        Err(QuantizationPlanError::SourceProjectionQuantizedOrLowRankAdapted { .. })
    ));
}
