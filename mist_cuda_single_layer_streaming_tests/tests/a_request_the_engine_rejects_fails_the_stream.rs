use std::sync::atomic::AtomicBool;

use mist_cuda_single_layer_streaming::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;
use mist_cuda_single_layer_streaming_tests::cuda_single_layer_streaming_tests_error::CudaSingleLayerStreamingTestsError;
use mist_cuda_single_layer_streaming_tests::tiny_streamed_readouts::tiny_streamed_readouts;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

#[test]
fn a_request_the_engine_rejects_fails_the_stream() {
    let readouts = tiny_streamed_readouts(
        &[DecisionRowsRequest {
            shared_prefix_token_ids: vec![3, 7, 1, 9],
            first_row: DecisionRow {
                suffix_token_ids: vec![12, 13],
                readout: DecisionRowReadout::FinalHiddenStates {
                    row_token_offsets: vec![0],
                },
            },
            later_rows: Vec::new(),
        }],
        &AtomicBool::new(false),
    );

    assert!(
        matches!(
            &readouts,
            Err(CudaSingleLayerStreamingTestsError::StreamFailed(
                CudaSingleLayerStreamingError::ActivationsNotStreamedThroughLayer {
                    layer_index: 0,
                    source,
                }
            )) if matches!(**source, CudaSingleLayerStreamingError::RequestNotSubmitted(_))
        ),
        "{readouts:?}"
    );
}
