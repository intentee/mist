use std::sync::atomic::AtomicBool;

use mist_cuda_shard_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_shard_quantization_tests::tiny_quantized_shard::TinyQuantizedShard;

#[test]
fn quantizing_a_tiny_model_twice_writes_identical_shards() {
    let requests = tiny_calibration_requests();

    assert_eq!(
        TinyQuantizedShard::quantized(&requests, &AtomicBool::new(false))
            .unwrap()
            .bytes()
            .unwrap(),
        TinyQuantizedShard::quantized(&requests, &AtomicBool::new(false))
            .unwrap()
            .bytes()
            .unwrap()
    );
}
