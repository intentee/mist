use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;
use mist_quantization_plan_tests::tiny_unquantized_qwen3_5_architecture::tiny_unquantized_qwen3_5_architecture;

#[test]
fn target_tensor_that_differs_from_its_source_is_rejected() {
    let target = tiny_fp8_qwen3_5_architecture();

    assert!(matches!(
        QuantizationPlan::of_architectures(
            &tiny_unquantized_qwen3_5_architecture(),
            &Qwen3_5Architecture {
                checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
                    norms: &F32Dtype,
                    ..target.checkpoint_weight_dtypes
                },
                ..target
            },
        ),
        Err(QuantizationPlanError::CopiedTensorDiffersFromSource { .. })
    ));
}
