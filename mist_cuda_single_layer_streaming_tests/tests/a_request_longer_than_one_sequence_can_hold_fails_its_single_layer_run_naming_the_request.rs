use mist_admission_controller::admission_controller_error::AdmissionControllerError;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_cuda_layer_by_layer_quantization_tests::constants::TINY_QUANTIZATION_MAX_CONTEXT_TOKENS;
use mist_cuda_single_layer_streaming::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;
use mist_cuda_single_layer_streaming_tests::cuda_single_layer_streaming_tests_error::CudaSingleLayerStreamingTestsError;
use mist_cuda_single_layer_streaming_tests::tiny_streamed_readouts::tiny_streamed_readouts;
use mist_sequence_memory_reservations::sequence_memory_reservations_error::SequenceMemoryReservationsError;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

#[test]
fn a_request_longer_than_one_sequence_can_hold_fails_its_single_layer_run_naming_the_request() {
    let request_of_prefix = |shared_prefix_token_ids: Vec<u32>| DecisionRowsRequest {
        first_row: DecisionRow {
            suffix_token_ids: vec![12],
            readout: DecisionRowReadout::FinalHiddenStates {
                row_token_offsets: vec![shared_prefix_token_ids.len()],
            },
        },
        shared_prefix_token_ids,
        later_rows: Vec::new(),
    };
    let readouts = tiny_streamed_readouts(&[
        request_of_prefix(vec![3, 7, 1, 9]),
        request_of_prefix(vec![
            3;
            usize::try_from(TINY_QUANTIZATION_MAX_CONTEXT_TOKENS)
                .unwrap()
        ]),
    ]);

    assert!(
        matches!(
            &readouts,
            Err(CudaSingleLayerStreamingTestsError::LayerNotStreamed {
                layer_index: 0,
                source: CudaSingleLayerStreamingError::RequestRejectedOnSubmission {
                    request_index: 1,
                    source,
                },
            }) if matches!(
                **source,
                InferenceEngineError::SubmissionRejected(
                    AdmissionControllerError::RequestCanNeverStart(
                        SequenceMemoryReservationsError::WorstCaseExceedsMaxKvPagesPerSequence { .. }
                    )
                )
            )
        ),
        "{readouts:?}"
    );
}
