use crate::decision_row::DecisionRow;
use crate::decision_row_readout::DecisionRowReadout;
use crate::whole_decision_row::WholeDecisionRow;
use crate::whole_decision_row_readout::WholeDecisionRowReadout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecisionRowsRequest {
    pub shared_prefix_token_ids: Vec<u32>,
    pub first_row: DecisionRow,
    pub later_rows: Vec<DecisionRow>,
}

impl DecisionRowsRequest {
    #[must_use]
    pub fn sharing_common_prefix(
        first_row: WholeDecisionRow,
        later_rows: Vec<WholeDecisionRow>,
    ) -> Self {
        let shared_prefix_length = later_rows.iter().fold(
            first_row.shareable_token_count,
            |shared_prefix_length,
             WholeDecisionRow {
                 token_ids,
                 shareable_token_count,
                 ..
             }| {
                shared_prefix_length.min(*shareable_token_count).min(
                    token_ids
                        .iter()
                        .zip(&first_row.token_ids)
                        .take_while(|(token_id, first_token_id)| token_id == first_token_id)
                        .count(),
                )
            },
        );
        let decision_row = |WholeDecisionRow {
                                token_ids, readout, ..
                            }: WholeDecisionRow| DecisionRow {
            suffix_token_ids: token_ids.into_iter().skip(shared_prefix_length).collect(),
            readout: match readout {
                WholeDecisionRowReadout::FinalHiddenStates { token_offsets } => {
                    DecisionRowReadout::FinalHiddenStates {
                        suffix_token_offsets: token_offsets
                            .into_iter()
                            .map(|token_offset| token_offset.saturating_sub(shared_prefix_length))
                            .collect(),
                    }
                }
                WholeDecisionRowReadout::LastTokenLogits => DecisionRowReadout::LastTokenLogits,
            },
        };

        Self {
            shared_prefix_token_ids: first_row
                .token_ids
                .iter()
                .take(shared_prefix_length)
                .copied()
                .collect(),
            first_row: decision_row(first_row),
            later_rows: later_rows.into_iter().map(decision_row).collect(),
        }
    }
}
