use crate::decision_row::DecisionRow;
use crate::decision_row_readout::DecisionRowReadout;
use crate::whole_decision_row::WholeDecisionRow;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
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
            Self::shareable_prefix_length(&first_row),
            |shared_prefix_length, later_row| {
                shared_prefix_length
                    .min(Self::shareable_prefix_length(later_row))
                    .min(
                        later_row
                            .token_ids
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
            readout,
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

    #[must_use]
    pub fn without_final_hidden_state_readouts(&self) -> Self {
        let without_hidden_state_readouts =
            |DecisionRow {
                 suffix_token_ids,
                 readout,
             }: &DecisionRow| DecisionRow {
                suffix_token_ids: suffix_token_ids.clone(),
                readout: match readout {
                    DecisionRowReadout::FinalHiddenStates { .. } => {
                        DecisionRowReadout::FinalHiddenStates {
                            row_token_offsets: Vec::new(),
                        }
                    }
                    DecisionRowReadout::LastTokenLogits => DecisionRowReadout::LastTokenLogits,
                },
            };

        Self {
            shared_prefix_token_ids: self.shared_prefix_token_ids.clone(),
            first_row: without_hidden_state_readouts(&self.first_row),
            later_rows: self
                .later_rows
                .iter()
                .map(without_hidden_state_readouts)
                .collect(),
        }
    }

    fn shareable_prefix_length(
        WholeDecisionRow {
            token_ids,
            readout,
            shareable_token_count,
        }: &WholeDecisionRow,
    ) -> usize {
        match readout {
            DecisionRowReadout::FinalHiddenStates { row_token_offsets } => row_token_offsets
                .iter()
                .copied()
                .fold(*shareable_token_count, usize::min),
            DecisionRowReadout::LastTokenLogits => token_ids
                .len()
                .saturating_sub(1)
                .min(*shareable_token_count),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DecisionRowsRequest;
    use crate::decision_row::DecisionRow;
    use crate::decision_row_readout::DecisionRowReadout;
    use crate::whole_decision_row::WholeDecisionRow;

    #[test]
    fn request_without_final_hidden_state_readouts_keeps_its_tokens_and_logit_readouts() {
        let request = |row_token_offsets: Vec<usize>| DecisionRowsRequest {
            shared_prefix_token_ids: vec![10],
            first_row: DecisionRow {
                suffix_token_ids: vec![11, 12],
                readout: DecisionRowReadout::FinalHiddenStates { row_token_offsets },
            },
            later_rows: vec![DecisionRow {
                suffix_token_ids: vec![13],
                readout: DecisionRowReadout::LastTokenLogits,
            }],
        };

        assert_eq!(
            request(vec![1, 2]).without_final_hidden_state_readouts(),
            request(Vec::new())
        );
    }

    #[test]
    fn shared_prefix_ends_before_the_first_token_a_row_reads_out() {
        let row = |token_ids: Vec<u32>, row_token_offsets: Vec<usize>| WholeDecisionRow {
            token_ids,
            readout: DecisionRowReadout::FinalHiddenStates { row_token_offsets },
            shareable_token_count: 3,
        };

        assert_eq!(
            DecisionRowsRequest::sharing_common_prefix(
                row(vec![10, 11, 12, 13], vec![1, 3]),
                vec![row(vec![10, 11, 12, 14], vec![3])],
            ),
            DecisionRowsRequest {
                shared_prefix_token_ids: vec![10],
                first_row: DecisionRow {
                    suffix_token_ids: vec![11, 12, 13],
                    readout: DecisionRowReadout::FinalHiddenStates {
                        row_token_offsets: vec![1, 3],
                    },
                },
                later_rows: vec![DecisionRow {
                    suffix_token_ids: vec![11, 12, 14],
                    readout: DecisionRowReadout::FinalHiddenStates {
                        row_token_offsets: vec![3],
                    },
                }],
            }
        );
    }

    #[test]
    fn shared_prefix_ends_before_the_last_token_of_a_row_read_for_its_logits() {
        let row = |token_ids: Vec<u32>| WholeDecisionRow {
            token_ids,
            readout: DecisionRowReadout::LastTokenLogits,
            shareable_token_count: 3,
        };

        assert_eq!(
            DecisionRowsRequest::sharing_common_prefix(
                row(vec![10, 11, 12]),
                vec![row(vec![10, 11, 12, 13])]
            )
            .shared_prefix_token_ids,
            [10, 11]
        );
    }
}
