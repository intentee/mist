use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

#[must_use]
pub fn tiny_evaluation_requests() -> Vec<DecisionRowsRequest> {
    vec![DecisionRowsRequest {
        shared_prefix_token_ids: vec![
            2, 7, 12, 17, 22, 27, 0, 5, 10, 15, 20, 25, 30, 3, 8, 13, 18, 23, 28, 1, 6,
        ],
        first_row: DecisionRow {
            suffix_token_ids: vec![17, 18, 19, 20],
            readout: DecisionRowReadout::FinalHiddenStates {
                row_token_offsets: vec![21, 24],
            },
        },
        later_rows: vec![DecisionRow {
            suffix_token_ids: vec![25, 26],
            readout: DecisionRowReadout::FinalHiddenStates {
                row_token_offsets: vec![22],
            },
        }],
    }]
}
