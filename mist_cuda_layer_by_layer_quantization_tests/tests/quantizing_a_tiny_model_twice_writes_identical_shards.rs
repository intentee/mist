use std::sync::atomic::AtomicBool;

use mist_cuda_layer_by_layer_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantized_shard::TinyQuantizedShard;

#[test]
fn quantizing_a_tiny_model_twice_writes_identical_shards() {
    let source = TinyQuantizationSource::written().unwrap();
    let requests = tiny_calibration_requests();
    let target = TinyQuantizationTarget::default();

    assert_eq!(
        TinyQuantizedShard::quantized(&source, &target, &requests, &[], &AtomicBool::new(false))
            .unwrap()
            .bytes()
            .unwrap(),
        TinyQuantizedShard::quantized(&source, &target, &requests, &[], &AtomicBool::new(false))
            .unwrap()
            .bytes()
            .unwrap()
    );
}
