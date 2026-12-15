use serde::Serialize;

use mist_decision_codec::decision_question_result::DecisionQuestionResult;

use crate::decision_escalation_result::DecisionEscalationResult;

/// One question's System-1 calibrated probability distribution plus optional System-2 escalation.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DecisionQuestionResponse {
    #[serde(flatten)]
    pub decision: DecisionQuestionResult,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub escalation: Option<DecisionEscalationResult>,
}
