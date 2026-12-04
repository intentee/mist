use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;
use mist_quantization_plan_tests::tiny_unquantized_qwen3_5_architecture::tiny_unquantized_qwen3_5_architecture;

#[test]
fn unused_source_tensor_is_rejected() {
    assert!(matches!(
        QuantizationPlan::of_architectures(
            &Qwen3_5Architecture {
                lm_head: Qwen3_5LmHead::Untied,
                ..tiny_unquantized_qwen3_5_architecture()
            },
            &tiny_fp8_qwen3_5_architecture(),
        ),
        Err(QuantizationPlanError::SourceTensorUnused { name }) if name == "lm_head.weight"
    ));
}
