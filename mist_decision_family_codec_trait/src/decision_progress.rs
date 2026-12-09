use crate::question_scores::QuestionScores;
use crate::rendered_round::RenderedRound;

#[derive(Clone, Debug, PartialEq)]
pub enum DecisionProgress<TPendingRound> {
    Completed {
        question_scores: Vec<QuestionScores>,
    },
    Continued {
        next_round: RenderedRound<TPendingRound>,
    },
}

impl<TPendingRound> DecisionProgress<TPendingRound> {
    #[must_use]
    pub fn completed_question_scores(self) -> Option<Vec<QuestionScores>> {
        match self {
            Self::Completed { question_scores } => Some(question_scores),
            Self::Continued { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_tokenized_decision_request::decision_row::DecisionRow;
    use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
    use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

    use super::DecisionProgress;
    use crate::rendered_round::RenderedRound;

    #[test]
    fn only_a_completed_decision_has_question_scores() {
        assert_eq!(
            [
                DecisionProgress::Completed {
                    question_scores: Vec::new(),
                },
                DecisionProgress::Continued {
                    next_round: RenderedRound {
                        rows_request: DecisionRowsRequest {
                            shared_prefix_token_ids: vec![1],
                            first_row: DecisionRow {
                                suffix_token_ids: vec![2],
                                readout: DecisionRowReadout::FinalHiddenStates {
                                    row_token_offsets: vec![1],
                                },
                            },
                            later_rows: Vec::new(),
                        },
                        pending_round: (),
                    },
                },
            ]
            .map(DecisionProgress::completed_question_scores),
            [Some(Vec::new()), None]
        );
    }
}
