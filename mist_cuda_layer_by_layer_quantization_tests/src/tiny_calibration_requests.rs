use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

#[must_use]
pub fn tiny_calibration_requests() -> Vec<DecisionRowsRequest> {
    [[3_u32, 7, 1, 9], [2, 5, 8, 11], [4, 4, 6, 1]]
        .into_iter()
        .map(|shared_prefix_token_ids| DecisionRowsRequest {
            first_row: DecisionRow {
                suffix_token_ids: vec![12, 13],
                readout: DecisionRowReadout::FinalHiddenStates {
                    row_token_offsets: vec![5],
                },
            },
            later_rows: vec![DecisionRow {
                suffix_token_ids: vec![14, 15, 16],
                readout: DecisionRowReadout::FinalHiddenStates {
                    row_token_offsets: vec![6],
                },
            }],
            shared_prefix_token_ids: shared_prefix_token_ids.to_vec(),
        })
        .collect()
}
