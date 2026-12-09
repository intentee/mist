use std::sync::atomic::AtomicBool;

use mist_cuda_layer_by_layer_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_layer_by_layer_quantization_tests::tiny_evaluation_requests::tiny_evaluation_requests;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_source::TinyQuantizationSource;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantization_target::TinyQuantizationTarget;
use mist_cuda_layer_by_layer_quantization_tests::tiny_quantized_shard::TinyQuantizedShard;
use mist_cuda_single_layer_streaming_tests::tiny_streamed_readouts::tiny_streamed_readouts_of_checkpoint;

#[test]
fn reference_evaluation_rows_advanced_through_the_calibration_statistics_upload_read_out_the_same_as_streaming_the_source_checkpoint()
 {
    let evaluation_requests = tiny_evaluation_requests();
    let source = TinyQuantizationSource::written().unwrap();
    let shard = TinyQuantizedShard::quantized(
        &source,
        &TinyQuantizationTarget::default(),
        &tiny_calibration_requests(),
        &evaluation_requests,
        &AtomicBool::new(false),
    )
    .unwrap();

    assert_eq!(
        shard
            .evaluation_readouts
            .reference_readout_vectors_of_each_request,
        tiny_streamed_readouts_of_checkpoint(
            &source.architecture,
            &source.checkpoint,
            &evaluation_requests
        )
        .unwrap()
        .readout_vectors_of_each_request
    );
}
