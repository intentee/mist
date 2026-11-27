use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;

#[tokio::test]
async fn decision_rows_submitted_after_the_engine_stopped_are_rejected() {
    let engine_client = TinyEngineThreadParts::load()
        .unwrap()
        .without_backend_state_slots()
        .start()
        .unwrap()
        .client();

    assert!(matches!(
        engine_client
            .submit_decision_rows(DecisionRowsRequest {
                shared_prefix_token_ids: Vec::new(),
                first_row: DecisionRow {
                    suffix_token_ids: vec![1],
                    readout: DecisionRowReadout::LastTokenLogits,
                },
                later_rows: Vec::new(),
            })
            .await,
        Err(EngineClientError::EngineStopped(_))
    ));
}
