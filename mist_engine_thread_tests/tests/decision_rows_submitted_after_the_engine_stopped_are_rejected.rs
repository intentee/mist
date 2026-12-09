use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

#[tokio::test]
async fn decision_rows_submitted_after_the_engine_stopped_are_rejected() {
    let engine_thread = TinyEngineThreadParts::load()
        .unwrap()
        .without_backend_batch_rows()
        .start()
        .unwrap();
    let engine_client = engine_thread.client();
    let answer = engine_client
        .submit_decision_rows(DecisionRowsRequest {
            shared_prefix_token_ids: Vec::new(),
            first_row: DecisionRow {
                suffix_token_ids: vec![1],
                readout: DecisionRowReadout::LastTokenLogits,
            },
            later_rows: Vec::new(),
        })
        .await;

    assert!(
        matches!(answer, Err(EngineClientError::EngineStopped(_)))
            && matches!(
                engine_thread.shutdown(),
                Err(EngineThreadError::InferenceEngineFailed(_))
            )
    );
}
