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
