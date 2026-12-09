use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

#[tokio::test]
async fn decision_rows_the_engine_rejects_are_reported() {
    assert!(matches!(
        tiny_engine_thread()
            .unwrap()
            .client()
            .submit_decision_rows(DecisionRowsRequest {
                shared_prefix_token_ids: Vec::new(),
                first_row: DecisionRow {
                    suffix_token_ids: Vec::new(),
                    readout: DecisionRowReadout::LastTokenLogits,
                },
                later_rows: Vec::new(),
            })
            .await,
        Err(EngineClientError::SubmissionRejected(
            InferenceEngineError::DecisionRowWithoutTokens { row_index: 0 }
        ))
    ));
}
