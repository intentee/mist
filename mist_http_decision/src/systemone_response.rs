use serde::Serialize;

use mist_decision_codec::decision_invariance_mode::DecisionInvarianceMode;

use crate::decision_question_response::DecisionQuestionResponse;

/// Response payload for `POST /v1/systemone`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SystemOneResponse {
    pub model: String,
    pub mode: DecisionInvarianceMode,
    pub temperature: f64,
    pub decisions: Vec<DecisionQuestionResponse>,
}
