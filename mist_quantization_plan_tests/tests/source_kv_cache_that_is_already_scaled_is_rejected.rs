use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_quantization_plan::quantization_plan::QuantizationPlan;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;
use mist_quantization_plan_tests::tiny_unquantized_qwen3_5_architecture::tiny_unquantized_qwen3_5_architecture;

#[test]
fn source_kv_cache_that_is_already_scaled_is_rejected() {
    let source = tiny_unquantized_qwen3_5_architecture();

    assert!(matches!(
        QuantizationPlan::of_architectures(
            &Qwen3_5Architecture {
                runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
                    kv_cache: tiny_fp8_qwen3_5_architecture()
                        .runtime_cache_dtypes
                        .kv_cache,
                    ..source.runtime_cache_dtypes
                },
                ..source
            },
            &tiny_fp8_qwen3_5_architecture(),
        ),
        Err(QuantizationPlanError::SourceKvCacheAlreadyScaled { layer_index: 3 })
    ));
}
