use std::sync::atomic::AtomicBool;

use mist_cuda_single_layer_streaming_tests::tiny_streamed_readouts::tiny_streamed_readouts;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

#[test]
fn a_forked_decision_row_reads_out_as_the_same_row_unforked() {
    let shared_prefix_token_ids: Vec<u32> = (0..301_u32)
        .map(|position| (position * 7 + 3) % 32)
        .collect();
    let row_crossing_a_chunk_boundary = DecisionRow {
        suffix_token_ids: vec![12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
        readout: DecisionRowReadout::FinalHiddenStates {
            row_token_offsets: vec![301, 305, 310],
        },
    };
    let row_completing_a_chunk = DecisionRow {
        suffix_token_ids: vec![22, 23, 24],
        readout: DecisionRowReadout::FinalHiddenStates {
            row_token_offsets: vec![301, 303],
        },
    };
    let readouts = tiny_streamed_readouts(
        &[
            DecisionRowsRequest {
                shared_prefix_token_ids: shared_prefix_token_ids.clone(),
                first_row: row_crossing_a_chunk_boundary.clone(),
                later_rows: vec![row_completing_a_chunk.clone()],
            },
            DecisionRowsRequest {
                shared_prefix_token_ids: shared_prefix_token_ids.clone(),
                first_row: row_crossing_a_chunk_boundary,
                later_rows: Vec::new(),
            },
            DecisionRowsRequest {
                shared_prefix_token_ids,
                first_row: row_completing_a_chunk,
                later_rows: Vec::new(),
            },
        ],
        &AtomicBool::new(false),
    )
    .unwrap();
    let [forked, unforked_first_row, unforked_later_row] =
        <[_; 3]>::try_from(readouts.readout_vectors_of_each_request).unwrap();

    assert_eq!(forked, [unforked_first_row, unforked_later_row].concat());
}
