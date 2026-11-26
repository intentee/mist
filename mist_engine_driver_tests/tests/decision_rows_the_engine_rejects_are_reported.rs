use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_driver_tests::tiny_engine_driver::tiny_engine_driver;
use mist_inference_engine::inference_engine_error::InferenceEngineError;

#[tokio::test]
async fn decision_rows_the_engine_rejects_are_reported() {
    assert!(matches!(
        tiny_engine_driver()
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
