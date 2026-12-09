use serde::Serialize;

use mist_decision_family_codec_trait::question_scores::QuestionScores;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NativeDecisionResponse {
    pub question_scores: Vec<QuestionScores>,
}
