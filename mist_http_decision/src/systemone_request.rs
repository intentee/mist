use serde::Deserialize;

use mist_decision_codec::decision_invariance_mode::DecisionInvarianceMode;
use mist_decision_codec::decision_question_input::DecisionQuestionInput;

/// Request payload for `POST /v1/systemone`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SystemOneRequest {
    pub model: String,
    pub state: String,
    pub questions: Vec<DecisionQuestionInput>,
    #[serde(default)]
    pub mode: DecisionInvarianceMode,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub escalate_below_confidence: Option<f64>,
}
