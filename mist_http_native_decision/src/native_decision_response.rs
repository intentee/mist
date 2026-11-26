use serde::Serialize;

use mist_decision::question_scores::QuestionScores;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NativeDecisionResponse {
    pub question_scores: Vec<QuestionScores>,
}
