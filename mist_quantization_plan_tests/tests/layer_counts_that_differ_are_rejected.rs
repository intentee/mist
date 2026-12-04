use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_layer_layout::Qwen3_5LayerLayout;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;
use mist_quantization_plan_tests::tiny_unquantized_qwen3_5_architecture::tiny_unquantized_qwen3_5_architecture;

#[test]
fn layer_counts_that_differ_are_rejected() {
    let target = tiny_fp8_qwen3_5_architecture();

    assert!(matches!(
        QuantizationPlan::of_architectures(
            &tiny_unquantized_qwen3_5_architecture(),
            &Qwen3_5Architecture {
                layer_layout: Qwen3_5LayerLayout {
                    layer_count: 8,
                    ..target.layer_layout
                },
                ..target
            },
        ),
        Err(QuantizationPlanError::LayerCountsDiffer {
            source_layer_count: 4,
            target_layer_count: 8
        })
    ));
}
