use std::sync::atomic::AtomicBool;

use mist_backend::backend::Backend;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_shard;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_layer_by_layer_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantized_shard::TinyQuantizedShard;

#[test]
fn quantized_tiny_model_serves_finite_logits() {
    let shard = TinyQuantizedShard::quantized(
        &TinyQuantizationSource::written().unwrap(),
        &TinyQuantizationTarget::default(),
        &tiny_calibration_requests(),
        &[],
        &AtomicBool::new(false),
    )
    .unwrap();
    let mut backend =
        tiny_cuda_backend_of_shard(&TinyQuantizationTarget::default().architecture, &shard.path)
            .unwrap();
    let recurrent_state_pages = tiny_recurrent_state_pages(&backend.profile(), 0).unwrap();
    let logits = step_vectors(
        &mut backend,
        vec![prefill_sequence(
            0,
            vec![0],
            recurrent_state_pages,
            vec![3, 7, 1, 9],
        )],
    )
    .unwrap();

    assert!(
        logits
            .iter()
            .flatten()
            .flatten()
            .all(|logit| logit.is_finite())
            && !logits.iter().flatten().flatten().count().eq(&0)
    );
}
