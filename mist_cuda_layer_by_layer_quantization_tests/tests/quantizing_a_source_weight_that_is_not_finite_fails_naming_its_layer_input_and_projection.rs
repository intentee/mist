use std::sync::atomic::AtomicBool;

use mist_cuda_layer_by_layer_quantization::cuda_shard_quantization_error::CudaShardQuantizationError;
use mist_cuda_layer_by_layer_quantization_tests::cuda_shard_quantization_tests_error::CudaShardQuantizationTestsError;
use mist_cuda_layer_by_layer_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_source_architecture::tiny_quantization_source_architecture;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantized_shard::TinyQuantizedShard;
use mist_gptq_hessian_conditioning::gptq_error::GptqError;
use mist_model_architecture_qwen3_5::qwen3_5_layer_stack::Qwen3_5LayerStack;
use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;

#[test]
fn quantizing_a_source_weight_that_is_not_finite_fails_naming_its_layer_input_and_projection() {
    let architecture = tiny_quantization_source_architecture();
    let down_projection = Qwen3_5TensorName::Layer {
        stack: Qwen3_5LayerStack::LanguageModel,
        layer_index: 0,
        tensor: Qwen3_5LayerTensor::MlpDownProj,
    }
    .checkpoint_name(&architecture.checkpoint_layout);
    let quantized = TinyQuantizedShard::quantized(
        &TinyQuantizationSource::written_with_first_weight_infinite(&down_projection).unwrap(),
        &TinyQuantizationTarget::default(),
        &tiny_calibration_requests(),
        &[],
        &AtomicBool::new(false),
    );

    assert!(
        matches!(
            &quantized,
            Err(CudaShardQuantizationTestsError::QuantizationNotRun(
                CudaShardQuantizationError::LayerNotQuantized {
                    layer_index: 0,
                    source,
                }
            )) if matches!(
                &**source,
                CudaShardQuantizationError::ProjectionsReadingOneInputNotQuantized { source_weight_tensor_names, source }
                    if *source_weight_tensor_names == [down_projection.clone()] && matches!(
                        &**source,
                        CudaShardQuantizationError::ProjectionNotQuantized {
                                source_weight_tensor_name,
                                source
                            }
                            if *source_weight_tensor_name == down_projection && matches!(
                                &**source,
                                CudaShardQuantizationError::WeightsNotPermuted(
                                    GptqError::NonFiniteWeight { weight_index: 0 }
                                )
                            )
                    )
            )
        ),
        "{quantized:?}"
    );
}
