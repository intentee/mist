use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;
use mist_f64_transformer_qwen3_5_loader::qwen3_5_reference_model::Qwen3_5ReferenceModel;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

#[tokio::test]
async fn decision_rows_submitted_to_the_engine_thread_are_read() {
    let row_readout_vectors = tiny_engine_thread()
        .unwrap()
        .client()
        .submit_decision_rows(DecisionRowsRequest {
            shared_prefix_token_ids: Vec::new(),
            first_row: DecisionRow {
                suffix_token_ids: vec![1, 2],
                readout: DecisionRowReadout::FinalHiddenStates {
                    row_token_offsets: vec![1],
                },
            },
            later_rows: Vec::new(),
        })
        .await
        .unwrap()
        .await
        .unwrap();

    assert_eq!(
        row_readout_vectors,
        vec![DecisionRowReadoutVectors {
            vectors: Qwen3_5ReferenceModel::load_tiny_synthetic_shard()
                .unwrap()
                .transformer
                .final_hidden_states(&[1, 2])
                .unwrap()
                .split_off(1),
        }]
    );
}
