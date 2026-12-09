use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;
use mist_quantization_plan_tests::tiny_unquantized_qwen3_5_architecture::tiny_unquantized_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[test]
fn projection_shapes_that_differ_are_rejected() {
    assert!(matches!(
        QuantizationPlan::of_architectures(
            &tiny_unquantized_qwen3_5_architecture(),
            &Qwen3_5Architecture {
                mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
                    intermediate_size: 128,
                    formats: Qwen3_5MlpProjectionFormats::Uniform(
                        ProjectionFormat::Fp8E4m3PerOutputChannel
                    ),
                }),
                ..tiny_fp8_qwen3_5_architecture()
            },
        ),
        Err(QuantizationPlanError::ProjectionShapesDiffer { .. })
    ));
}
