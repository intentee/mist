use serde::Deserialize;

use mist_decision_request::decision_question::DecisionQuestion;

use crate::native_question_kind::NativeQuestionKind;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NativeDecisionQuestion {
    pub name: String,
    pub instructions: String,
    pub kind: NativeQuestionKind,
}

impl From<NativeDecisionQuestion> for DecisionQuestion {
    fn from(
        NativeDecisionQuestion {
            name,
            instructions,
            kind,
        }: NativeDecisionQuestion,
    ) -> Self {
        Self {
            name,
            instructions,
            kind: kind.into(),
        }
    }
}
