use serde::Deserialize;

use mist_decision_request::decision_request::DecisionRequest;

use crate::native_decision_question::NativeDecisionQuestion;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NativeDecisionRequest {
    pub state: String,
    pub questions: Vec<NativeDecisionQuestion>,
}

impl From<NativeDecisionRequest> for DecisionRequest {
    fn from(NativeDecisionRequest { state, questions }: NativeDecisionRequest) -> Self {
        Self {
            state,
            questions: questions.into_iter().map(Into::into).collect(),
        }
    }
}
