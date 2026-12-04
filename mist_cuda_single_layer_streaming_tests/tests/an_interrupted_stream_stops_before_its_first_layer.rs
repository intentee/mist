use std::sync::atomic::AtomicBool;

use mist_cuda_shard_quantization_tests::tiny_calibration_requests::tiny_calibration_requests;
use mist_cuda_single_layer_streaming::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;
use mist_cuda_single_layer_streaming_tests::cuda_single_layer_streaming_tests_error::CudaSingleLayerStreamingTestsError;
use mist_cuda_single_layer_streaming_tests::tiny_streamed_readouts::tiny_streamed_readouts;

#[test]
fn an_interrupted_stream_stops_before_its_first_layer() {
    let readouts = tiny_streamed_readouts(&tiny_calibration_requests(), &AtomicBool::new(true));

    assert!(
        matches!(
            readouts,
            Err(CudaSingleLayerStreamingTestsError::StreamFailed(
                CudaSingleLayerStreamingError::Interrupted { layer_index: 0 }
            ))
        ),
        "{readouts:?}"
    );
}
