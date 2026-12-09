use std::sync::atomic::AtomicBool;

use mist_cuda_layer_by_layer_quantization::cuda_shard_quantization_error::CudaShardQuantizationError;
use mist_cuda_layer_by_layer_quantization_tests::cuda_shard_quantization_tests_error::CudaShardQuantizationTestsError;
use mist_cuda_layer_by_layer_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantized_shard::TinyQuantizedShard;

#[test]
fn an_interrupted_quantization_stops_before_its_first_layer() {
    let quantized = TinyQuantizedShard::quantized(
        &TinyQuantizationSource::written().unwrap(),
        &TinyQuantizationTarget::default(),
        &tiny_calibration_requests(),
        &[],
        &AtomicBool::new(true),
    );

    assert!(
        matches!(
            quantized,
            Err(CudaShardQuantizationTestsError::QuantizationNotRun(
                CudaShardQuantizationError::Interrupted { layer_index: 0 }
            ))
        ),
        "{quantized:?}"
    );
}
