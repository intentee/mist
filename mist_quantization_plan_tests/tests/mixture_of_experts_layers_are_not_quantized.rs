use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;

#[test]
fn mixture_of_experts_layers_are_not_quantized() {
    assert!(matches!(
        QuantizationPlan::of_architectures(
            &tiny_qwen3_5_moe_architecture(),
            &tiny_qwen3_5_moe_architecture(),
        ),
        Err(QuantizationPlanError::MixtureOfExpertsLayerUnsupported { layer_index: 0 })
    ));
}
